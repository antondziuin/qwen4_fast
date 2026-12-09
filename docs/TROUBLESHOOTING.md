# Troubleshooting

Start every diagnosis with the built-in health check and daemon log:

```bash
qwen4 doctor                 # checks GPU/Metal, binary, shared cache, port, and live /health
qwen4 status                 # shows warm daemon PID, port, backend, and context window
tail -n 80 ~/.qwen4_fast/server.log
```

---

## 1. Installation & Weight Downloads

### Slow weight downloads or `hf_xet` fallback
`tools/download_weights.py` uses **`hf_xet`** (Hugging Face's content-addressed chunked CAS transfer) for `5×–30×` faster downloads with a single-line aggregate ETA bar, falling back automatically to 4-connection resumable HTTP byte-range downloads if `hf_xet` is unavailable.
- **Speed up rate-limited downloads:** export a free Hugging Face read token (`export HF_TOKEN=hf_...` on Linux/macOS, `$env:HF_TOKEN="hf_..."` in PowerShell) before running `install.sh` / `deploy.ps1`.
- **Ensure `hf_xet` is installed in the isolated venv:**
  ```bash
  ~/.qwen4_fast/venv/bin/python -m pip install -U huggingface_hub hf-xet
  ```

### Interrupted download (`Ctrl+C` or network drop)
Downloads write to `.part` files and atomically rename on completion, guarded by `<track>/.complete.json`. Simply **re-run the same install command** — completed files and byte ranges resume automatically without re-downloading.

### Avoiding duplicate 27–45 GB downloads across clones
`qwen4_fast` stores weights in a **machine-wide shared cache** (`~/.qwen4_fast/models`) and automatically detects legacy `./models` or `~/qwen4_fast/models` folders. To move the cache to a secondary SSD:
```bash
export QWEN4_MODELS_DIR="/mnt/nvme/qwen4_models"
bash deploy.sh --serve --models-dir "$QWEN4_MODELS_DIR"
```

### Windows PowerShell execution policy or `qwen4` not found
- If running `deploy.ps1` locally is blocked by execution policy:
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\deploy.ps1
  ```
- `deploy.ps1` installs `qwen4.cmd` into `%USERPROFILE%\.qwen4_fast\bin` and creates a Desktop launcher (`Start qwen4_fast.cmd`). If `qwen4` is not recognized in a fresh shell, add `%USERPROFILE%\.qwen4_fast\bin` to your User `PATH` and reopen PowerShell.

---

## 2. NVIDIA CUDA & VRAM Issues

### `libcublas.so.12: cannot open shared object file` (Linux without CUDA Toolkit)
`deploy.sh` checks `ldd` on prebuilt binaries and automatically installs lightweight `nvidia-cublas-cu12` / `nvidia-cuda-runtime-cu12` wheels into `~/.qwen4_fast/venv` (zero full CUDA Toolkit required). If you run `./qwen4_fast_iq` manually outside `tools/serve.py`, add the wheel library path:
```bash
export LD_LIBRARY_PATH="$(~/.qwen4_fast/venv/bin/python -c 'import glob,os,site; print(":".join(glob.glob(os.path.join(site.getsitepackages()[0],"nvidia","*","lib"))))'):${LD_LIBRARY_PATH:-}"
```

### Blackwell (`RTX 50xx` / `RTX PRO 4500`) driver or `--build-from-source` errors
- Prebuilt `qwen4_fast` (`sm_120a`) requires an **NVIDIA R570+ driver** supporting CUDA 12.8+ (check with `nvidia-smi`).
- Local compilation with `--build-from-source` requires **CUDA Toolkit 12.8+** (`nvcc --version`).

### Out of Memory (OOM) on 12 GB GPUs (`RTX 3060 / 3080 Ti / 4070 Ti / 5070`)
- Ensure the hot-expert routing profile is enabled (`--expert-profile profiles/expert_profile_q4ep.bin`) and KV cache is `--kv int8` (at `64K`–`128K`) or `--kv int4` (at `256K`). This caps VRAM at `11.63 GiB`.
- Close GPU-heavy background apps (browsers with hardware acceleration, games, other local LLMs).
- **Host System RAM:** 12 GB GPUs place the `10.73 GiB` PLE table, `0.95 GiB` `token_embd`, and cold expert tail in zero-copy UVA pinned host RAM. **32 GB system RAM is strongly recommended** (16 GB hosts may hit OS paging).

### Windows WSL2 memory cap (`Cannot allocate pinned UVA memory`)
By default, WSL2 caps Linux VM memory at 50% of Windows host RAM, which can reject pinned UVA allocations (`11–21 GiB`). Increase the limit in `%USERPROFILE%\.wslconfig`, then run `wsl --shutdown`:
```ini
[wsl2]
memory=24GB
```
*(Or run natively on Windows via `deploy.ps1`, which avoids WSL2 memory overhead completely.)*

### Multi-GPU machines (picking a specific GPU)
`deploy.sh` and `tools/serve.py` automatically select your highest-VRAM NVIDIA GPU unless `CUDA_VISIBLE_DEVICES` is set:
```bash
CUDA_VISIBLE_DEVICES=1 qwen4 opencode
```

---

## 3. Apple Silicon Metal Issues (`macOS arm64`)

### Desktop stutter or memory pressure on 16 GB Macs
Wave 13 enforces a safe **`9.76 GiB`** desktop wired ceiling (`phys_footprint ≈ 9.8–10.0 GiB`, well below M2 Pro 16 GB's `11.84 GiB` `recommendedMaxWorkingSetSize`).
- Keep default **`--max-seq 16384 --kv int8`** on 16 GB Macs (use `65536` on 24 GB+ Macs).
- If heavy apps (Docker Desktop, Android Studio, local VMs, or 50+ browser tabs) hold >6 GB of wired/compressed RAM, close them before starting the daemon.
- Never override `--max-seq` past your unified RAM tier; exceeding `recommendedMaxWorkingSetSize` triggers macOS kernel paging and destroys throughput.

### Building `qwen4_fast_metal` from source fails
Prebuilt `qwen4_fast_metal` (`133 KiB`) downloads automatically with zero Xcode required. If you pass `--build-from-source` or run `make -f Makefile.metal`, install Xcode Command Line Tools first:
```bash
xcode-select --install
make -f Makefile.metal
```

---

## 4. Local Server, Context Limits & Coding Tools

### `Port 8080 is already in use`
- Check if `qwen4_fast` itself is already running (`qwen4 status` / `qwen4 stop`).
- Or pass `--port 8081` (or let `tools/serve.py --auto-port` pick the next open port automatically).

### `context_length_exceeded` in OpenCode / Claude Code / Codex
`tools/serve.py` validates prompt length before generation and returns a structured OpenAI/Anthropic `context_length_exceeded` error so clients like OpenCode trigger **automatic conversation compaction**.
- On 16 GB Macs, the default context is `16,384` tokens (compact more frequently or start a fresh thread for large codebases).
- On 12–16 GB NVIDIA GPUs, increase context up to `256K` with `--kv int4`; on 24–48 GB GPUs, up to `1M` with `--kv int4`.

### Claude Code prompts for Anthropic cloud login
Run `qwen4 connect claude --write --check`. It writes project-local `.claude/settings.local.json` (`ANTHROPIC_BASE_URL=http://127.0.0.1:8080`, `ANTHROPIC_AUTH_TOKEN=local`, `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`) and seeds `"hasCompletedOnboarding": true` in `~/.claude.json` if missing.

### Phone / Tailscale QR returns `401 Unauthorized`
Off-localhost requests require the persistent Bearer token displayed when launching `qwen4 --phone` (`Authorization: Bearer <token>` or `x-api-key: <token>`). Loopback (`127.0.0.1`) requires no key. Re-run `qwen4 --phone` to print the current URL, QR code, and token.

### Updating to the latest release
```bash
qwen4 update   # pulls latest repo scripts and refreshes prebuilt release binaries without re-downloading weights
```
