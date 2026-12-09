# `AGENTS.md` — Engineering Guide for Coding Agents

This file gives coding agents (OpenCode, Claude Code, Codex, Antigravity, etc.) the exact repository layout, build commands, and non-negotiable verification gates for `qwen4_fast`.

---

## 1. Repository Architecture Map

`qwen4_fast` contains **three independent native C++17 inference engines** plus a lightweight zero-PyTorch Python CLI/server layer and a React/Vite benchmark site:

| Path | Ownership & Purpose |
|---|---|
| `csrc/engine.cu`, `csrc/model_format.hpp`, `csrc/kernels_w*.cuh`, `csrc/kernels_tc.cuh`, `csrc/kernels_longctx.cuh`, `csrc/kernels_dflash2.cuh`, `csrc/kernels_ops.cuh` | **Blackwell `sm_120a` engine (`qwen4_fast`)**: `NVFP4`/`MXFP6`/`MXFP8`, `jmeans-MXFP6` exact BF16 `lm_head`, QSA Top-2048 FP8-TC sparse attention, static CUDA Mega-Graphs + PDL, up to `1M` context (`--fp6` / `--fp4`). |
| `csrc/engine_iq.cu`, `csrc/model_format_iq.hpp`, `csrc/kernels_iq_w4.cuh`, `csrc/kernels_iq_sm86.cuh`, `csrc/ggml_iq_*.cuh` | **Multi-arch CUDA engine (`qwen4_fast_iq`)**: single fatbin (`sm_80 + sm_86 + sm_89 + sm_90 + sm_120`) for all 13 GGML quant formats (`IQ1_M`..`Q8_0`), FP16/INT8-TC prefill, Chunk-64 WY GDN, hot-VRAM/cold-UVA 12 GB profile, `--cvec`. |
| `csrc/metal/engine_metal.mm`, `csrc/metal/kernels_iq.metal`, `csrc/metal/nvme_store.hpp`, `csrc/metal/sam_lookup.hpp`, `csrc/metal/ggml_iq_tables_metal.h` | **Apple Silicon Metal 3.1 engine (`qwen4_fast_metal`)**: single-binary arm64 Objective-C++, register-direct `simdgroup_half8x8::thread_elements()`, NVMe `F_NOCACHE=1` PLE + pre-warmed `1,536`-slot cold-expert LRU, `SamLookup` `T=64` burst edit. Reuses `csrc/model_format_iq.hpp` directly. |
| `csrc/sampling.cuh` | Exact deterministic Top-64 sampling (`temperature`, `top_p`, `top_k`, `seed`) and exact speculative rejection sampling shared across CUDA engines. |
| `tools/serve.py`, `tools/chat_ui.html` | Stdlib `ThreadingHTTPServer` speaking OpenAI `/v1/chat/completions`, Anthropic `/v1/messages` (+ `count_tokens`), and OpenAI `/v1/responses`, plus built-in web/mobile PWA UI. |
| `tools/scaffold.py`, `tools/download_weights.py`, `install.sh`, `deploy.sh`, `deploy.ps1` | Onboarding, `hf_xet` direct CAS downloader with shared `~/.qwen4_fast/models` cache, Day-2 `qwen4` CLI (`opencode`, `chat`, `--phone`, `connect`, `doctor`, `update`, `status`, `stop`). |
| `tools/pack_weights.py`, `tools/pack_gguf_iq.py`, `tools/eval_*.py`, `tools/bench_iq_3090_4070.py` | Offline weight packers and benchmark/quality/KLD evaluation harnesses. |
| `docs/`, `README.md`, `BENCHMARK_REPORT.md`, `MAC_METAL_SPEC.md` | User documentation, reconciled benchmarks, troubleshooting, safety, and Chinese translation. |
| `web/` | Interactive benchmarks & GPU picker site (`qwen4-fast.vercel.app`, Vite + React + TypeScript). |

---

## 2. Build Commands

```bash
# 1. Blackwell sm_120a engine (CUDA 12.8+):
nvcc -O3 -std=c++17 --use_fast_math -Icsrc \
  -gencode=arch=compute_120a,code=sm_120a \
  -Xcompiler -fopenmp csrc/engine.cu -o qwen4_fast -lcudart

# 2. Multi-arch GGUF/IQ engine (sm_80..120 fatbin, or target your local sm_XX):
nvcc -O3 -std=c++17 --use_fast_math -Icsrc \
  -gencode arch=compute_80,code=sm_80 \
  -gencode arch=compute_86,code=sm_86 \
  -gencode arch=compute_89,code=sm_89 \
  -gencode arch=compute_90,code=sm_90 \
  -gencode arch=compute_120,code=sm_120 \
  csrc/engine_iq.cu -lcublas -o qwen4_fast_iq

# 3. Apple Silicon Metal 3.1 engine (macOS arm64):
make -f Makefile.metal

# 4. Installer & Python CI checks (mirrors .github/workflows/ci.yml):
bash -n install.sh deploy.sh && python3 -m py_compile tools/*.py

# 5. Web dashboard (Node.js):
cd web && npm ci && npm run build
```

---

## 3. Non-Negotiable Engineering & Verification Gates

1. **Gate A — Strict `0`-Diff Speculative Parity (MANDATORY on every engine change):**
   - Under deterministic greedy (`temp=0`), `--mode dflash2` and `--mode hybrid` **MUST match `--mode nospec` 100% token-for-token (`0` mismatches)** across all board prompts and long-context tests.
   - When modifying `csrc/sampling.cuh` or sampling paths, verify exact greedy parity at `temp=0` AND exact rejection-sampling distribution equivalence at `temp > 0`.
2. **Gate B — Accuracy & KLD Regression Guard:**
   - Never trade away model quality silently. Any quantization, kernel math, or attention change must be checked against `tools/eval_accuracy.py` (HumanEval-164 / GSM8K-200) or `tools/eval_kld.py` (Dual-Track KLD vs BF16).
   - Never report estimated, extrapolated, or stale `tok/s` / accuracy numbers in docs or commit messages — cite only directly measured runs with saved logs in `benchmarks/`.
3. **Zero Register Spills & Memory Ceilings:**
   - On CUDA hot kernels (`engine.cu`, `engine_iq.cu`), inspect `cuobjdump --dump-resource-usage` and keep `STACK: 0` (zero local-memory spills) on `sm_86`, `sm_89`, and `sm_120a`.
   - On `qwen4_fast_metal` (16 GB Macs), never allocate wired `MTLBuffer`s past `recommendedMaxWorkingSetSize` headroom (Wave 13 safe ceiling `~9.76 GiB`); always verify zero macOS swap thrashing.
4. **Decoupling & Zero Heavy Runtime Dependencies:**
   - Keep `csrc/engine.cu` (Blackwell) and `csrc/engine_iq.cu` (multi-arch) cleanly isolated unless explicitly updating shared headers like `csrc/sampling.cuh`.
   - `install.sh`, `deploy.sh`, `deploy.ps1`, `tools/serve.py`, `tools/scaffold.py`, and `tools/download_weights.py` **MUST NOT require PyTorch or `transformers`** at runtime (only `tokenizers`, `jinja2`, `huggingface_hub`, `hf-xet`, and Python stdlib).
5. **Non-Destructive User Configs & Localhost Security:**
   - Any code editing user configs (`opencode.json`, `.claude/settings.local.json`, `~/.codex/config.toml`, `~/.hermes/config.yaml`, `~/.pi/agent/models.json`) must back up existing files and merge non-destructively.
   - Keep `tools/serve.py` bound to `127.0.0.1` by default, and always enforce Bearer / `x-api-key` auth on off-localhost (`0.0.0.0`) requests.
6. **Windows / MSVC Portability & CI Discipline:**
   - Watch for MSVC CUDA quirks in `csrc/engine.cu` and `csrc/engine_iq.cu` (e.g., nested-lambda `constexpr` captures and POSIX-only headers `#ifdef _WIN32`).
   - `.github/workflows/ci.yml` gates pushes/PRs with shell (`bash -n`), PowerShell AST parsing, Python compile/unit tests, and `macos-15` Metal builds; `.github/workflows/build-release.yml` builds Linux (`sm_80..120a`), Windows (`sm_80..120a`), and macOS (`arm64`) release archives with `SHA256SUMS.txt` and `release-manifest.json`.
