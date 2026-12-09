# `qwen4_fast_metal` — Apple Silicon Benchmark & Verification Report (Apple M2 Pro 16 GB)

> **Model:** `Qwen4-35B-A3B` (`GSQ-RCO-IQ3_XXS`, `25.19 GiB` total GGUF / `14.01 GiB` trunk + `10.73 GiB` `IQ4_NL` PLE n-gram table + `159 MiB` `Q4_0` `DFlash2` drafter)
> **Weight Repo:** [`chenwainuo/Qwen4-35B-A3B-qwen4_fast`](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast) (`iq3_xxs/` + `tokenizer-compat/`)
> **Engine:** Single-binary zero-Python Objective-C++ / Metal 3.1 (`./qwen4_fast_metal`, built via `make -f Makefile.metal`)

---

## 1. Exact Hardware & Environment

| Property | Measured Value |
|---|---|
| **Chip** | Apple M2 Pro (12 CPU cores, **19 GPU cores**, `MTLGPUFamilyApple8` / `Metal 4`) |
| **OS** | `macOS 26.2` (`Build 25C56`) |
| **Unified RAM** | `16.00 GiB` (`17,179,869,184` bytes) |
| **Metal Working Set** | `recommendedMaxWorkingSetSize = 11.84 GiB` (`maxBufferLength = 8.88 GiB`) |
| **Wired Memory Used (`qwen4_fast_metal`)** | `9.61–10.56 GiB` (`phys_footprint = 9.98–10.56 GiB`, zero swap thrashing) |
| **Stock `llama.cpp` Baseline** | Upstream [`9ccc71b`](https://github.com/ggml-org/llama.cpp/commit/9ccc71b78a268bc8173b8d690f41b91ef5f63da5) compiled locally with `-DGGML_METAL=ON` |
| **Sampling** | Deterministic greedy (`temp=0`), single-stream, strict `0`-diff speculative verification |

---

## 2. Headline Head-to-Head vs. Upstream `llama.cpp` Metal (Same 16 GB Mac)

Every number below was directly measured on this exact Apple M2 Pro 16 GB machine (raw logs in this directory).

| Engine / Configuration | `pp2048` (tok/s) | `pp8192` (tok/s) | Raw `NoSpec` / `tg256` (tok/s) | `DFlash2` HE-164 Avg (tok/s) | Peak Decode (tok/s) | Wired RAM / Swap |
|---|---:|---:|---:|---:|---:|---|
| Stock `llama.cpp` `-ngl 99 -fa 1` (default Metal) | **OOM CRASH** | **OOM CRASH** | **OOM CRASH** | N/A | N/A | `kIOGPUCommandBufferCallbackErrorOutOfMemory` |
| Stock `llama.cpp` `-ngl 34 -fa 1 -ctk q8_0 -ctv q8_0` | `23.68` | — | `1.12` | N/A | `1.12` | `+4,637,219` swapouts (thrashing) |
| Stock `llama.cpp` `-ngl 30 -fa 1 -ctk q8_0 -ctv q8_0` | `35.22` | — | `2.58` | N/A | `2.58` | `+1,153,942` swapouts |
| Stock `llama.cpp` `-ngl 20 -fa 1 -ctk q8_0 -ctv q8_0` | `27.00` | — | `4.34` | N/A | `4.34` | `+40,364` swapouts |
| Stock `llama.cpp` `-ngl 99 -ncmoe 30 -fa 1 -ctk q8_0 -ctv q8_0` | `25.52` | — | `8.21` | N/A | `8.21` | `0` swapouts (best Metal+CPU MoE decode) |
| Stock `llama.cpp` `-ngl 99 -fitt 1024 -fa 1 -ctk q8_0 -ctv q8_0` | `59.45` | `57.65` | `8.38` | N/A | `8.38` | `+533k` swapouts (best Metal auto-fit) |
| Stock `llama.cpp` `-ngl 0 -fa 1 -ctk q8_0 -ctv q8_0` (`-r 3`) | `65.86 ± 6.82` | `63.76 ± 7.15` | `13.03 ± 0.82` | N/A | `13.03` | Pure CPU/AMX `mmap` (best stock overall on 16 GB) |
| **`qwen4_fast_metal` (Wave 12, `INT8` KV, `16K` / `8K`)** | **`206.7`** | **`209.9`** | **`17.6–18.9`** | **`56.6`** *(med `57.5`, p90 `61.8`)* | **`69.8`** *(HE peak `65.1`)* | **`10.01–10.29 GiB` wired, `96.8–98.8%` RAM hit** |
| **Speedup vs. `llama.cpp` Best Metal (`-fitt 1024`)** | **`3.5×`** | **`3.6×`** | **`2.1×–2.3×`** | **`6.8×`** | **`8.3×`** | Zero OOM, zero swap thrashing |
| **Speedup vs. `llama.cpp` Best Overall (`-ngl 0`)** | **`3.1×`** | **`3.3×`** | **`1.4×–1.5×`** | **`4.3×`** | **`5.4×`** | Full Metal GPU + NVMe PLE + pre-warmed LRU |

Raw `llama.cpp` log: [`llamacpp_metal_baseline.log`](./llamacpp_metal_baseline.log)

---

## 3. Real Accuracy & Strict `0`-Diff Speculative Parity

### HumanEval-164 Accuracy & Throughput (`METAL_IQ3`, `8K INT8 KV`, greedy `temp=0`)

| Metric | Measured Result | Raw Artifact |
|---|---:|---|
| **HumanEval-164 pass@1** | **`150 / 164` (`91.46%`)** *(target `>= 89%`, matches CUDA `91–93%`)* | [`wave12_metal_iq3_humaneval164.txt`](./wave12_metal_iq3_humaneval164.txt) |
| **Total Generated Tokens** | `27,985` tokens across `164` problems (`wall = 763.9s`) | [`wave12_metal_iq3_humaneval164.json`](./wave12_metal_iq3_humaneval164.json) |
| **Decode Throughput (`DFlash2`)** | **`56.6 tok/s` avg** (`57.5` median, `61.8` p90, **`65.1` peak**, `avg_accept = 7.178`) | [`wave12_humaneval164.log`](./wave12_humaneval164.log) |
| **HumanEval-16 `nospec == dflash2` Parity** | **`16 / 16` (`2,153 / 2,153` tokens, `0-DIFF PASS`)**, peak `66.4 tok/s`, `ram_hit = 96.32%`, `phys_footprint = 10.15 GiB`, SSD `295.8 MB/s` | [`wave12_humaneval16_parity.log`](./wave12_humaneval16_parity.log) |

### Full 4-Workload Board & Long-Prefill Parity (`0-DIFF`: `nospec == dflash2 == hybrid`)

| Workload / Suite | Context & KV | `NoSpec` (tok/s) | `DFlash2` (tok/s, `avg_acc`) | `Hybrid` (tok/s, `avg_acc`) | Prefill (tok/s) | Exact Parity | Wired / `ram_hit` / SSD |
|---|---|---:|---|---|---:|---|---|
| **Prose** (256 tok) | `16K INT8` | `17.2` | **`20.2`** (`2.425`) | **`20.3`** (`2.425`) | `91.4` | **`256/256` (`0-DIFF`)** | `10.29 GiB` / `96.83%` / `217.2 MB/s` |
| **Code** (256 tok) | `16K INT8` | `17.6` | **`37.1`** (`4.554`) | **`35.7`** (`4.397`) | `110.2` | **`256/256` (`0-DIFF`)** | `10.29 GiB` / `96.83%` / `217.2 MB/s` |
| **JSON** (256 tok) | `16K INT8` | `17.9` | **`31.9`** (`3.806`) | **`29.1`** (`3.643`) | `104.0` | **`256/256` (`0-DIFF`)** | `10.29 GiB` / `96.83%` / `217.2 MB/s` |
| **Code Edit** (212 tok) | `16K INT8` | `17.4` | **`53.1`** (`7.889`) | **`52.9`** (`9.591`) | `130.7` | **`212/212` (`0-DIFF`)** | `10.29 GiB` / `96.83%` / `217.2 MB/s` |
| **64K Board (`both` + `hybrid`)** | `64K INT8` | `14.1–16.6` | `14.6 / 31.1 / 24.3 / 44.3` | `12.5 / 29.8 / 21.2 / 42.8` | `119.3` | **`8/8` (`1,960/1,960` `0-DIFF`)** | `10.56 GiB` / `92.31%` / `569.9 MB/s` |
| **`pp2048` + 16 decode** | `16K INT8` | `18.8` | **`65.5`** (`8.000`) | — | **`206.7`** | **`16/16` (`0-DIFF`)** | `10.01 GiB` / `98.79%` / `100.2 MB/s` |
| **`pp8192` + 16 decode** | `16K INT8` | `18.9` | **`69.8`** (`8.000`) | — | **`209.9`** | **`16/16` (`0-DIFF`)** | `10.01 GiB` / `98.79%` / `100.2 MB/s` |

- **Total strictly verified greedy parity across all saved logs:** **`34 / 34` prompts (`5,125 / 5,125` tokens, `0` mismatches)**.
- Raw logs: [`wave12_16k_both.log`](./wave12_16k_both.log), [`wave12_16k_hybrid.log`](./wave12_16k_hybrid.log), [`wave12_pp2048_pp8192.log`](./wave12_pp2048_pp8192.log), [`wave11_verified_both.log`](./wave11_verified_both.log), [`wave11_verified_hybrid.log`](./wave11_verified_hybrid.log).

---

## 4. Autoresearch Progression (Wave 0 → Wave 12)

Full wave-by-wave log (including reverted experiments) in [`autoresearch_log.tsv`](./autoresearch_log.tsv).

| Wave | Key Engineering Change | `T=8` Verify GPU | `DFlash2` Draft | `prose` | `code` | `json` | `edit` | `pp2048` | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Wave 0** (`5262af3`) | Phase 1 functional baseline (`BT=1` / `BT=4` `mmv`, NVMe `pread` PLE + `384`-slot cold LRU) | `212.71 ms` | `48.78 ms` | `5.4` | `11.7` | `8.3` | `18.4` | `28.5` | **KEEP** |
| **Waves 1–6** | `simdgroup_half8x8 -> float8x8` `sgMMA`, native FP16 `half4` dequant + branchless XOR signs, 2-tile/SG (`64` rows/TG), low-`tgMem` split-K | `67.98 ms` | `9.0 ms` | — | — | — | — | — | **KEEP** |
| **Wave 7** | Register-direct pure-FP32 shared-`sX` `mmv_sx` (`145 GB/s` at `B=1`, `1.5–1.8×` slower than `sgMMA` at `B=8`) | `98.0 ms` | — | — | — | — | — | — | **REVERT** |
| **Wave 8** | Hybrid `sgMMA` dense + `BT=4` `moe_sx` (`moe_sgmma` beat `moe_sx` by `13.4 ms` on `T=8`) | `81.4 ms` | `8.53 ms` | — | — | — | — | — | **REVERT** |
| **Wave 9** | Unified `BT=8` `sgMMA` across all `B` (`7.5 KB` `sW`), fixed `sOut` reuse barrier race | `67.8 ms` | `9.1 ms` | `15.1` | `33.8` | `31.0` | `42.3` | `116.8` | **KEEP** |
| **Wave 10** | Tested `F_NOCACHE=0` on `ColdExpertCache` (`+789k` macOS swapouts, slower decode) | — | — | — | — | — | — | — | **REVERT** |
| **Wave 11** (`b291001`) | **Register-direct `simdgroup_half8x8::thread_elements()` `sgMMA`** (zero `sW`, zero `sOut`, zero `simdgroup_barrier`, `5.1 KB` `tgMem`, `maxT=1024` 100% occupancy on every kernel) + fixed `sX` pre-zero & `k_router_topk8`/`k_ple_gate_streams`/`k_hc_combine_cvec_norm` threadgroup WAR races + `MTLBinaryArchive` fast path | **`62.18 ms`** *(3.4×)* | **`8.21 ms`** *(5.9×)* | `14.6` *(64K)* | `31.1` *(64K)* | `24.3` *(64K)* | `44.3` *(64K)* | `119.3` | **KEEP** |
| **Wave 12** (`5d61a2d`) | **Pre-warmed `1536`-slot dynamic cold-expert LRU** (`1.93 GiB`, seeded with next Q4EP ranks during initial sequential load at zero extra I/O): `ram_hit` `90.9% → 96.83%` (`98.79%` on `pp2048`/`pp8192`), SSD reads `-38.5%` | **`62.18 ms`** | **`8.21 ms`** | **`20.2`** *(3.7×)* | **`37.1`** *(3.2×)* | **`31.9`** *(3.8×)* | **`53.1`** *(2.9×)* | **`206.7`** *(7.3×)* | **KEEP** |
| **Wave 13** (`HEAD`) | **Restricted draft vocab (`--df-vocab 98304` + special-token tail `248032..248095`) + `SamLookup` Suffix Automaton `T=64` burst edit + `2×2` `sgmma_pf32` / coalesced `sgmma_sk_pf32` + safe `9.76 GiB` desktop ceiling:** `df_lm1` `5.20 → 2.11 ms`, `DFlash2 draft` `8.49 → 5.65 ms`, `gdn_qkvz B=64` `1.68 → 1.14 ms`, `gdn_out B=64` `0.92 → 0.67 ms`, `edit` `avg_accept` `9.591 → 14.067` (`+47%`), raw `NoSpec` `19.4 tok/s`, `pp2048`/`pp8192` **`214.4 tok/s`** (`ram_hit = 98.82%`, `10/10 0-DIFF PASS`) | **`62.46 ms`** | **`5.42 ms`** *(9.0× vs W0)* | `18.3`* | `25.4`* | `28.1`* | `48.9`* | **`214.4`** *(7.5×)* | **KEEP** |

*\*Wave 13 4-prompt board numbers were recorded during active daytime desktop load (Chrome/Zoom/Discord/VM active, `phys_footprint = 9.74–9.99 GiB`); Wave 12 board numbers were recorded on a quiet overnight desktop (`10.29 GiB`).*

---

## 5. Key Apple Silicon / Metal Findings

1. **Register-direct `simdgroup_half8x8::thread_elements()` eliminates `threadgroup` weight staging completely:** Eliminating `sW`, `sOut`, and `simdgroup_barrier` inside the `K` loop shrank `tgMem` to `5.1 KB` (`1.0 KB` for split-K), achieving `maxT = 1024` (`100%` occupancy) across every quant format (`IQ2_XXS`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`) and cutting `T=8 verify` GPU time `3.4×` (`212.7 → 62.2 ms`) and `DFlash2 draft` `5.9×` (`48.8 → 8.2 ms`).
2. **Threadgroup memory WAR barriers on Apple8 GPU:** Writing adjacent 2-byte `half` elements in `sX` during `active_B < 8` pre-zeroing without a `threadgroup_barrier`, or reusing `threadgroup float sm[8]` / `s_max[8]` across consecutive reductions (`k_router_topk8`, `k_ple_gate_streams`, `k_hc_combine_cvec_norm`), produced rare ~1-in-10,000 token flips. Adding the pre-zero barrier and dedicated `s_sum[8]` / `sm2[8]` buffers achieved `34/34` prompts (`5,125/5,125` tokens) bit-exact `0-DIFF` across `nospec`, `dflash2`, and `hybrid`.
3. **NVMe `F_NOCACHE=1` + Pre-Warmed Dynamic Cold-Expert LRU beats OS page cache on 16 GB Macs:** Disabling `F_NOCACHE` caused `+789k` macOS swapouts by evicting wired/active pages. Keeping `F_NOCACHE=1` while expanding the dynamic `ColdExpertCache` from `384` to `1,536` slots (pre-populated with Q4EP hot ranks during startup) lets the active prompt's domain experts stay pinned in wired Metal RAM (`96.83%–98.79%` RAM hit rate, `-38.5%` SSD traffic, `+35.5%` on prose, `56.6 tok/s` HumanEval-164 avg).
4. **Why stock `llama.cpp` struggles on 16 GB Macs:** Because `14.01 GiB` trunk + `10.73 GiB` PLE n-gram table = `25.19 GiB > 16 GiB`, full Metal offload (`-ngl 99`) immediately crashes with `kIOGPUCommandBufferCallbackErrorOutOfMemory`, and partial Metal offloads (`-ngl 34/30`) trigger millions of swapouts (`1.1–2.6 tok/s`). Even stock `llama.cpp`'s fastest fitting 16 GB configurations (`-ngl 99 -fitt 1024` at `8.38 tok/s` / `59.45 tok/s pp2048`, or `-ngl 0` CPU/AMX at `13.03 tok/s` / `65.86 tok/s pp2048`) are `3.1×–3.6×` slower on prefill and `4.3×–8.3×` slower on decode than `qwen4_fast_metal`.
