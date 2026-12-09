# Safety, Privacy & Operational Security

`qwen4_fast` is designed to run **100% locally** on hardware you control, with zero cloud model calls and zero telemetry. This document details its network boundaries, config hygiene, weight provenance, and safe practices for agentic coding.

---

## 1. Network Exposure & Authentication Defaults

| Mode | Bind Address | Authentication | Intended Use |
|---|---|---|---|
| **Default (`qwen4`, `deploy.sh --serve`)** | `127.0.0.1:8080` *(loopback only)* | None required on loopback | Local OpenCode, Claude Code, Codex, Cline, Browser UI |
| **Phone / LAN (`qwen4 --phone` / `--lan`)** | `0.0.0.0:8080` *(opt-in only)* | **Persistent per-machine Bearer token** enforced on every non-loopback request (`401` without `Authorization: Bearer <token>` or `x-api-key`) | Private Tailscale mesh or trusted home LAN |

**Operational recommendations:**
- **Prefer Tailscale over raw LAN or port-forwarding.** When Tailscale is installed, `qwen4 --phone` automatically detects your `100.x.y.z` Tailscale IP so traffic stays end-to-end WireGuard-encrypted.
- **Do not expose port `8080` directly to the public internet.** `tools/serve.py` is a lightweight local stdlib HTTP server without TLS termination or multi-tenant rate limiting. If remote access beyond Tailscale is required, place it behind a TLS reverse proxy (Caddy/Nginx) with strict access controls.
- **Zero telemetry:** Neither the native C++/CUDA/Metal engines nor `tools/serve.py` / `tools/scaffold.py` send analytics, prompts, or usage metrics anywhere. Network calls occur only when you explicitly download weights from Hugging Face, fetch release binaries from GitHub Releases, or install a requested CLI harness.

---

## 2. Non-Destructive Tool Configuration

`qwen4 connect <tool> [--write] [--check]` and project scaffolding follow strict non-clobbering rules:
- **Preview before writing:** Running `qwen4 connect <tool>` without `--write` shows the exact config diff/snippet before modifying any file.
- **Project-scoped where supported:** OpenCode (`opencode.json`), Claude Code (`.claude/settings.local.json`), and Codex (`.codex/config.toml`) are written inside the active project folder so your global cloud subscriptions and default profiles stay untouched.
- **Backups on shared user files:** When updating shared configs (`~/.codex/config.toml`, `~/.hermes/config.yaml`, `~/.pi/agent/models.json`, `~/.claude.json`), `qwen4_fast` creates timestamped/named backups (e.g., `.bak`) and merges only the `qwen4_fast` provider/profile section — preserving existing keys, gateways, and cloud providers.

---

## 3. Weight Provenance, Integrity & Licensing

- **License:** Both the `qwen4_fast` codebase and pre-packed weights in [`chenwainuo/Qwen4-35B-A3B-qwen4_fast`](https://huggingface.co/chenwainuo/Qwen4-35B-A3B-qwen4_fast) are distributed under **Apache-2.0**.
- **Upstream Weight Lineage:**
  - `nvfp4/` — packed via `tools/pack_weights.py` from [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
  - `iq3_xxs/` — packed via `tools/pack_gguf_iq.py` from [`alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF`](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).
  - `tokenizer-compat/` — derived directly from official [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).
  - You can also re-pack directly from upstream safetensors or any GGUF quant (`IQ4_XS` through `Q8_0`) offline using `tools/pack_weights.py` / `tools/pack_gguf_iq.py`.
- **Download Integrity:** `tools/download_weights.py` uses atomic `.part` → final file renames and verifies every downloaded file size against `<track>/.complete.json` before marking a track ready.
- **Binary Provenance & SHA-256 Verification:** Prebuilt release archives (`qwen4_fast-linux-x86_64.tar.gz`, `qwen4_fast-windows-x86_64.zip`, `qwen4_fast-macos-arm64.tar.gz`) are built transparently in GitHub Actions (`.github/workflows/build-release.yml`) alongside `SHA256SUMS.txt` and `release-manifest.json`. Both `deploy.sh` and `deploy.ps1` verify SHA-256 checksums against `SHA256SUMS.txt` before extracting binaries and refuse mismatched archives. You can pin a specific release tag via `QWEN4_RELEASE_TAG=v0.3.0`, or compile locally from source with `bash deploy.sh --build-from-source`.

---

## 4. Agentic Coding & Tool-Execution Boundaries

- **Inference-only server:** `qwen4_fast` generates token completions and parses structured `<tool_call>` payloads; it **never executes shell commands, edits files, or accesses the network on behalf of the model**.
- **Execution happens in your client harness:** Tools such as OpenCode, Claude Code, Codex CLI, Cline, and Hermes execute commands and file edits under *their* permission prompts and sandboxes.
- **Recommended safeguards:**
  - Work inside version-controlled `git` repositories so every agentic diff is reviewable and reversible.
  - Keep tool-approval prompts enabled when working on repositories containing secrets, deployment credentials, or untrusted third-party code (prompt injection in source files/issues can manipulate local models just like cloud models).
  - Use containers or isolated workspaces when running autonomous benchmark/test loops.

---

## 5. Model Behavior & Optional `--cvec` Disclosure

- The `iq3_xxs/` weight pack derives from `alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF` (an abliterated community quant of `Qwen4-35B-A3B`), and `qwen4_fast_iq` supports an optional `--cvec` activation-steering vector for local research (`0.00 ms` latency overhead).
- If you require standard upstream alignment behavior, pack an unmodified upstream GGUF (such as `Unsloth UD-Q4_K_M` or `Q4_K`/`Q6_K`/`Q8_0`) via `tools/pack_gguf_iq.py`, or run the `nvfp4/` track on 32 GB+ Blackwell GPUs. Users are responsible for complying with applicable laws and organizational policies in their deployment environment.

---

## 6. Reporting Security Issues

If you discover a security vulnerability (for example in `tools/serve.py` request handling, authentication, path validation, or native binary memory safety), please report it privately via **GitHub Security Advisories** on [`chenwainuo/qwen4_fast`](https://github.com/chenwainuo/qwen4_fast/security) rather than opening a public issue.
