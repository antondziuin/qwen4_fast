# Use `qwen4_fast` with Strata, Unsloth Studio & Third-Party UIs

`qwen4_fast` is the engine; bring whichever frontend you already like. The local server (`tools/serve.py`) speaks **OpenAI `/v1/chat/completions`**, **OpenAI `/v1/responses`**, and **Anthropic `/v1/messages`**, so desktop and web chat apps can connect to it directly. Nothing extra to install, and you keep the same 0-diff speculative decoding.

[Strata Desktop](#strata-desktop) · [Unsloth Studio](#unsloth-studio) · [Cherry Studio](#cherry-studio) · [Open WebUI](#open-webui) · [Chatbox](#chatbox) · [Any other client](#any-other-openai--anthropic-client) · [Troubleshooting](#troubleshooting)

---

## 1. Start the server

```bash
qwen4 chat                 # or: qwen4   /   python3 tools/serve.py
curl -s http://127.0.0.1:8080/v1/models -H "Authorization: Bearer local"   # should list qwen4-35b-a3b
```

| Setting | Value |
|---|---|
| **Base URL** (OpenAI-compatible) | `http://127.0.0.1:8080/v1` |
| **Base URL** (Anthropic-compatible) | `http://127.0.0.1:8080` |
| **API key** | `local` (loopback default). With `qwen4 --phone` / `0.0.0.0`, use the Bearer token it prints. |
| **Model ID** | `qwen4-35b-a3b` (auto-discovered via `GET /v1/models`) |

> [!IMPORTANT]
> **Free your VRAM first.** Unload or stop the app's own local model (Strata's built-in engine, a model loaded in Unsloth Studio, Ollama, etc.) before chatting. If two engines hold the GPU at once, both slow down or run out of memory.

---

## Strata Desktop

[github.com/Niko1221/Strata](https://github.com/Niko1221/Strata). You get Strata's desktop chat, files, and live preview, with `qwen4_fast` doing the inference.

1. Stop Strata's built-in local engine so your GPU VRAM is free.
2. Open **Settings → Models → Add custom connection** and fill in:

   | Field | Value |
   |---|---|
   | Display name | `qwen4_fast` |
   | Base URL | `http://127.0.0.1:8080/v1` |
   | Protocol | **OpenAI Chat** (`openai-chat`) |
   | API key | `local` (or leave blank) |
   | Reasoning format | `auto` |

3. Fetch/save models (`qwen4-35b-a3b`), then pick it in the chat model picker.

## Unsloth Studio

[github.com/unslothai/unsloth](https://github.com/unslothai/unsloth). You get Unsloth Studio's full desktop UI (artifacts, branching/rewind, RAG, web search, MCP, sandboxed tools), with `qwen4_fast` doing the inference.

1. Unload any local model inside Unsloth Studio to free VRAM.
2. Open **Settings → Connections → Model Servers** and add a server of type:
   - **llama.cpp** or **vLLM** *(recommended)*. These types keep `chat_template_kwargs` and the `top_k` / `min_p` sampling params, and Studio's tool-call healing stays on.
   - or **Custom** (generic OpenAI-compatible).
3. Set **Base URL** `http://127.0.0.1:8080/v1`, **API key** `local`, **Model** `qwen4-35b-a3b`.

## Cherry Studio

[cherry-ai.com](https://cherry-ai.com)

1. **Settings → Model Providers → Add**, Provider Type **OpenAI** (OpenAI-compatible).
2. **API Host** `http://127.0.0.1:8080/v1`, **API Key** `local`.
3. Add the model `qwen4-35b-a3b` and select it in a chat.

## Open WebUI

[openwebui.com](https://openwebui.com)

1. **Admin Panel → Settings → Connections → OpenAI API**.
2. Add `http://127.0.0.1:8080/v1` with key `local`. The model list comes from `GET /v1/models`.
3. Or set the connection at launch instead:

   ```bash
   OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=local open-webui serve --port 3000
   ```

> [!WARNING]
> **Port clash:** Open WebUI also listens on `8080` by default. Run it on another port (for example `--port 3000` as above, or `-p 3000:8080` in Docker) so it doesn't collide with `qwen4_fast`.

**Running Open WebUI in Docker:**

- **Docker Desktop (macOS / Windows):** use `http://host.docker.internal:8080/v1` as the connection URL.
- **Linux Docker:** `qwen4_fast` listens on loopback only by default, so a bridged container can't reach it. Use host networking and keep `127.0.0.1`:

  ```bash
  docker run -d --network=host -e PORT=3000 \
    -e OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 -e OPENAI_API_KEY=local \
    -v open-webui:/app/backend/data --name open-webui ghcr.io/open-webui/open-webui:main
  ```

## Chatbox

[chatboxai.app](https://chatboxai.app)

1. **Settings → Model Provider → Add Custom Provider**, API Mode **OpenAI API Compatible**.
2. **API Host** `http://127.0.0.1:8080/v1`, **API Key** `local`.
3. **Model** `qwen4-35b-a3b`.

On a phone, run `qwen4 --phone` and use the Tailscale/LAN URL plus the Bearer token it prints instead of `127.0.0.1` / `local`.

## Any other OpenAI / Anthropic client

Jan, AnythingLLM, LobeChat, LibreChat, Msty, Enchanted (iOS/macOS), SillyTavern, or anything else with a "custom OpenAI-compatible endpoint" setting:

| Client speaks | Base URL | API key | Model |
|---|---|---|---|
| OpenAI Chat Completions / Responses | `http://127.0.0.1:8080/v1` | `local` | `qwen4-35b-a3b` |
| Anthropic Messages | `http://127.0.0.1:8080` | `local` | `qwen4-35b-a3b` |

For coding agents (OpenCode, Claude Code, Codex CLI, Pi, Hermes), use `qwen4 connect <tool> --write --check` instead. It backs up your config and merges the changes without overwriting anything. See [Coding Tools](../README.md#coding-tools).

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Connection refused | Check the server is running (`qwen4 doctor`). From Docker, see [Open WebUI → Docker](#open-webui). |
| `401 Unauthorized` | Off-localhost (`--phone` / `0.0.0.0`) requests need the Bearer token, not `local`. |
| Model not listed | Type `qwen4-35b-a3b` manually, or check that `curl http://127.0.0.1:8080/v1/models` responds. |
| Out of memory / very slow | Another engine is holding VRAM. Unload the app's built-in model, or `qwen4 stop` and restart. |

More fixes: [`docs/TROUBLESHOOTING.md`](TROUBLESHOOTING.md) · Security defaults: [`docs/SAFETY.md`](SAFETY.md)
