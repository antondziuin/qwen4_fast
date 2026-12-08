# Fork Notes: Windows RTX 5080 (16 GB `sm_120`) + `Qwen4-35B-A3B-GDN-SAPO` Support

This repository is a community fork of [**`chenwainuo/qwen4_fast`**](https://github.com/chenwainuo/qwen4_fast) (Apache-2.0 license preserved verbatim; all core CUDA/Metal kernels, DFlash2 speculative decoding, and engine architecture belong to upstream `chenwainuo/qwen4_fast`).

## What This Fork Adds

1. **16 GB GPU OOB Crash Fix (`csrc/engine_iq.cu`):**
   - Upstream allocated `d_hc_part4` for `max_verify_T` rows (`16` on 14–20 GiB GPUs), while `forward_target_body` runs `exact_path = (is_verify || B <= 64)` and writes `B` rows for any prefill chunk with `17 <= B <= 64` (including ordinary 36-token chat prompts).
   - Fixed to `std::max(max_verify_T, 64)` (+0.19 MiB) — verified `6/6` `0-DIFF PASS` on `B = 17, 36, 48, 64, 529, 576`.
2. **Windows Zero-Commit UVA `mmap` + WDDM Allocation Order (`csrc/engine_iq.cu`):**
   - Replaces private-commit `cudaHostAlloc` on `_WIN32` with `CreateFileMappingA(PAGE_READONLY) + MapViewOfFile(FILE_MAP_READ) + cudaHostRegister(cudaHostRegisterMapped | cudaHostRegisterReadOnly)` for the read-only `10.73 GiB` PLE-Q4 table, `0.95 GiB` `embed_tokens`, and `0.25 GiB` DFlash2 codebooks (with automatic fallback to `cudaHostAlloc`).
   - Saves **~11.5 GiB** of Windows pagefile commit charge, drops PLE load time to **0.00s**, and allocates cold-expert `h_exp_uva` before `d_exp_vram` so WDDM does not starve GART mappings near ~98% VRAM.
3. **12 GB Null-Deref Guard & Fail-Fast Quant Guards (`csrc/engine_iq.cu`):**
   - Guards `!W.is_s8tc && X_q8 != nullptr` for `Q8_0` `output_hc.{down,up}` on 12 GB GPUs, and validates `embed_tokens == BF16`, `ple.conv1d == BF16`, `F32` norms, and supported `DISPATCH_GGML_TYPE` quants at load time.
4. **Unsloth Dynamic / `Qwen4-35B-A3B-GDN-SAPO` Auto-Conversion in Packer (`tools/pack_gguf_iq.py`):**
   - Upstream-compatible auto-detection: passes `BF16` tensors through byte-identically, and losslessly converts `token_embd.weight` (`IQ4_NL -> BF16` via pure-NumPy IEEE-754 RNE, streaming 4096 rows at ~32 MB RAM) and `blk.1.ple_conv1d.weight` (`F16 -> BF16`).
   - All 40 active MoE layers of `Qwen4-35B-A3B-GDN-SAPO v1.1.1` (`IQ2_S`/`IQ3_XXS`/`IQ3_S`) are packed **byte-exact with 0% re-quantization** (the 3 `Q2_K` tensors live exclusively in skipped MTP `blk.40`).
5. **OpenCode Compatibility Hardening (`tools/serve.py`):**
   - Fixes Windows backslash stripping in `--engine-cmd`, normalizes `input_text`/`output_text` content parts, and maps OpenCode reasoning effort aliases (`medium -> high`, `minimal -> low`, `none -> off`, and `reasoning.effort` dict).
6. **One-Command Hugging Face Launcher with Mandatory Disk Space Check (`tools/launch_hf.py`, `run_v2.ps1`, `run_t16.ps1`):**
   - Auto-downloads [`AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-GGUF) (`v2`) or [`AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF`](https://huggingface.co/AntonDziuin/Qwen4-35B-A3B-GDN-SAPO-Abliterated-GGUF) (`t16`), deduplicates the shared `11.52 GB` `PLE-Q4` table + `RadixArk/Qwen4-35B-A3B-Dflash2` + Qwen4 `tokenizer-compat`, packs `.q4iq` atomically, and launches `tools/serve.py`.
   - **Always checks free disk space before downloading or packing** (per target drive/filesystem, with `2.0 GiB` safety headroom) and aborts cleanly with a clear shortfall table and `--models-dir` hint if space is insufficient.
7. **Opt-In `ElasticKV` 3-Tier Dynamic Context (`--dynamic-ctx`: `csrc/elastic_kv.cuh`, `csrc/kernels_iq_{sm86,w4}.cuh`, `csrc/engine_iq.cu`, `tools/{serve,launch_hf}.py`):**
   - Replaces static upfront `max_seq` allocation when `--dynamic-ctx` is enabled (stock static path remains 100% untouched by default). Starts at `0` KV pages and grows lazily on demand during prefill and generation up to `1M+` virtual tokens without restarting or truncating output.
   - **3-Tier Paged Hierarchy (64-token 4 KiB-aligned pages):** **Tier 0 GPU VRAM** (pins Page 0 attention sinks + active tail) → **Tier 1 Pinned Zero-Copy UVA Host RAM** (full CUDA Graphs preserved with zero host sync!) → **Tier 2 NVMe SSD Swap** (`FILE_FLAG_OVERLAPPED | FILE_FLAG_NO_BUFFERING | FILE_FLAG_DELETE_ON_CLOSE` on Windows / `O_DIRECT` on Linux, clean-page 0-write re-eviction, parallel sparse `fault_in_ssd_pages()`, mandatory 2 GiB free disk guard).
   - Exposes `--kv-vram-mb`, `--kv-ram-mb`, `--kv-ssd-dir`, `--kv-ssd-mb`, `--kv-trim-idle`, `--auto-grow-output` (`max_new=0` until EOS), and live `GET /v1/kv-stats` + `/health` telemetry.

---

## Verified RTX 5080 16 GB (Windows 11, `sm_120`) Benchmarks

Measured with `qwen4_fast_iq.exe --max-seq 32768 --kv int8 --vram-reserve-mb 512 --expert-profile profiles/expert_profile_q4ep.bin` (`temp=0` greedy, `2,960 / 2,960` tokens **100% 0-DIFF parity** vs `T=1`, `6/6` OOB prompt lengths `17..576` PASS, cross-checked against `llama.cpp` `--temp 0` with `48–65` exact leading token matches):

| Benchmark | `v2-UD-Graft` (`13.88G`) `T=1` | `v2-UD-Graft` Spec (`acc`) | `t16` Abliterated (`14.12G`) `T=1` | `t16` Abliterated Spec (`acc`) | `llama.cpp` `v2` (`temp=0`) |
|---|---:|---:|---:|---:|---:|
| **Prose / Reasoning** (`256` gen) | `137.4 t/s` | **`220.4 t/s`** (`3.00×` DF2) | `134.8 t/s` | **`244.0 t/s`** (`3.61×` DF2) | — |
| **Python Coding** (`256` gen) | `138.3 t/s` | **`357.6 t/s`** (`4.94×` DF2) | `135.7 t/s` | **`304.1 t/s`** (`4.64×` DF2) | `127.4 t/s` |
| **Math Step-by-Step** (`256` gen) | `137.4 t/s` | **`429.0 t/s`** (`5.54×` DF2) | `139.6 t/s` | **`382.0 t/s`** (`5.22×` DF2) | `124.2 t/s` |
| **Code Edit / Refactor** (`384` gen) | `137.7 t/s` | **`850.5 t/s`** (`14.22×` Hybrid) | `128.5 t/s` | **`518.2 t/s`** (`10.21×` Hybrid) | — |
| **Prefill `pp2048`** | **`5,681.6 t/s`** | `222.8 t/s` (`3.62×` DF2) | **`5,513.9 t/s`** | `173.3 t/s` (`2.98×` DF2) | — |
| **VRAM / Experts / RAM** | `15.1 GiB` peak · `96.7%` VRAM (`9,906/10,240`) · `13.3 GiB` RAM | — | `15.4 GiB` peak · `95.1%` VRAM (`9,737/10,240`) · `13.6 GiB` RAM | — | — |

### `ElasticKV` (`--dynamic-ctx`) RTX 5080 16 GB Verification (`100% 0-DIFF` Across All 3 Tiers)

| Test (`v2-UD-Graft` + `DFlash2`, `95.1%` experts in VRAM) | Context | Prefill | Decode (`Hybrid/DF2`) | Memory Tier Distribution | Result |
|---|---:|---:|---:|---|:---:|
| **4-Way Parity (Static == VRAM == UVA RAM == NVMe SSD)** (`INT8`) | `5,900` | `3,256 t/s` | **`232.0 t/s`** (RAM) · **`167.3 t/s`** (SSD) | Forced spill: `209` VRAM / `455` RAM / `276` SSD pg | **100% 0-DIFF PASS** |
| **HTTP Dynamic Growth (`4K → 32K → 66K+`, `INT8`)** | `66,171` | `1,329 t/s` | **`171.4 t/s`** (`4.00×` acc) | `256 MiB` VRAM → live Tier 1 UVA RAM spill | **PASS** (`20/20` pytest) |
| **Live 256K 50%-Depth Needle (`INT4`)** | `262,169` | `1,531 t/s` (`2.86m`) | **`129.4 t/s`** (`4.33×` acc) | `512 MiB` VRAM (`13,756` pg) + `1.0 GiB` UVA RAM (`27,214` pg) | **PASS** (`NEEDLE-256K-7391`) |
| **Live 1M 50%-Depth Needle (`INT4`)** | **`1,000,015`** | `662 t/s` (`25.2m`) | **`120.1 t/s`** (`4.00×` acc) | `512 MiB` VRAM (`13,756` pg) + `5.22 GiB` UVA RAM (**91.2%** KV in RAM!) | **PASS** (`NEEDLE-1M-98421`) |
| **GPU 1M 3-Tier Stress (`tests/test_elastic_kv.exe --only-1m`)** | **`1,048,576`** | `12.0 s` total | `fault_in`: `284.9 ms` (`5,120` pg) | `512 MiB` VRAM + `2.35 GiB` RAM + `3.23 GiB` NVMe (`94,730` writes) | **BIT-EXACT PASS** (`0` err) |

---

## Quickstart

### 1. Build `qwen4_fast_iq` (CUDA 12.8+ for `sm_120`)

```powershell
# Windows (inside VS 2022 x64 Native Tools Command Prompt with CUDA 12.8+)
nvcc -O3 -std=c++17 --use_fast_math -gencode arch=compute_120,code=sm_120 csrc\engine_iq.cu -lcublas -o qwen4_fast_iq.exe
```

```bash
# Linux (Ampere + Ada + Blackwell fatbin)
nvcc -O3 -std=c++17 --use_fast_math \
  -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_120,code=sm_120 \
  csrc/engine_iq.cu -lcublas -o qwen4_fast_iq
```

### 2. Python Dependencies

```bash
pip install numpy huggingface_hub tokenizers jinja2 safetensors torch
```
*(PyTorch + safetensors are only used once to pack `RadixArk/Qwen4-35B-A3B-Dflash2` into `dflash2_q4.q4iq`.)*

### 3. Disk Space Requirements & Pre-Flight Dry-Run

Fresh install peak NVMe space required (including `2.0 GiB` safety headroom; pass `--delete-raw-shard1` to reclaim `~14 GiB` after `.q4iq` packing):
- **First preset (`v2` or `t16`):** ~`42 GiB` peak during download+pack (`~26 GiB` steady-state with `--delete-raw-shard1`).
- **Adding the second preset:** shares the `11.52 GB` `PLE-Q4` table, `DFlash2`, and tokenizer — only needs ~`30 GiB` peak (`~14.5 GiB` steady-state with `--delete-raw-shard1`).

```powershell
# Check exact space budget & HF availability without downloading:
python tools/launch_hf.py --preset v2 --dry-run
python tools/launch_hf.py --preset t16 --dry-run

# Windows one-command launch (downloads missing files, packs .q4iq, serves OpenCode API on :18091):
.\run_v2.ps1 -DeleteRawShard1
.\run_t16.ps1 -DeleteRawShard1

# Opt-in ElasticKV dynamic context up to 1M tokens (VRAM -> UVA RAM -> NVMe SSD):
.\run_v2.ps1 -DynamicCtx -KvVramMb 512 -KvRamMb 16384 -KvSsdDir "C:\tmp_qwen4_fast\kv_swap" -KvSsdMb 32768 -AutoGrowOutput

# Cross-platform launch pointing to a specific NVMe drive:
python tools/launch_hf.py --preset v2 --models-dir /path/to/nvme/qwen4_fast --delete-raw-shard1
```

*(Optional local override: create a gitignored `local_config.json` in the repo root to point directly at existing `.q4iq` / `PLE-Q4` / `tokenizer-compat` paths on disk with zero re-download.)*

### 4. OpenCode Config Snippet (`~/.config/opencode/opencode.json`)

```json
{
  "provider": {
    "qwen4_fast": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Qwen4 Fast (RTX 5080 DFlash2)",
      "options": {
        "baseURL": "http://127.0.0.1:18091/v1",
        "apiKey": "local",
        "timeout": 600000
      },
      "models": {
        "qwen4-fast-v2": {
          "name": "Qwen4-35B-A3B v1.1.1 GDN-SAPO (13.88G · DFlash2)",
          "limit": { "context": 32768, "output": 16384 },
          "reasoning": true,
          "tool_call": true,
          "modalities": { "input": ["text"], "output": ["text"] },
          "interleaved": { "field": "reasoning_content" },
          "cost": { "input": 0, "output": 0 }
        },
        "qwen4-fast-t16": {
          "name": "Qwen4-35B-A3B v1.1.1 Abliterated t16 (14.12G · DFlash2)",
          "limit": { "context": 32768, "output": 16384 },
          "reasoning": true,
          "tool_call": true,
          "modalities": { "input": ["text"], "output": ["text"] },
          "interleaved": { "field": "reasoning_content" },
          "cost": { "input": 0, "output": 0 }
        }
      }
    }
  }
}
```

## Caveats
- Deterministic greedy decoding (`temp=0`) only, single-stream lock, no KV/GDN prefix reuse across turns, text-only (no vision/LoRA) — best used as a `2.8×–6.7×` faster coding/refactor/math/OpenCode engine alongside `llama.cpp` for stochastic chat.
