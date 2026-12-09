#!/usr/bin/env python3
"""
Interactive CLI harness launcher, Day-2 daemon manager (`qwen4`), phone QR helper,
and project scaffolder for qwen4_fast.

Supports:
  [1] Browser Chat UI   (built-in dark web + mobile PWA at http://127.0.0.1:8080)
  [2] Claude Code       (official `claude` via /v1/messages + .claude/settings.local.json)
  [3] Codex CLI         (official `codex` via /v1/responses + non-clobbering profile)
  [4] OpenCode          (`opencode` + deep-merged opencode.json)
  [5] Pi                (`pi` + schema-valid ~/.pi/agent/models.json)
  [6] Hermes            (`hermes` + Telegram/Discord gateway safe YAML merge)
  [7] OpenClaude        (`openclaude` CLI wrapper)
  [8] Cline / Cursor / API Server Only (/v1 + /v1/messages + /v1/responses)

Also supports:
  --collect-choices <file> : Ask all user choices UP FRONT (8s) + optionally install CLI tool
                             BEFORE downloading 25-42 GiB weights.
  --apply-choices <file>   : Boot/reuse warm server daemon, scaffold project, and launch harness.
  --phone / --lan          : Bind LAN/Tailscale with persistent Bearer token + terminal QR code.
  --status / --stop        : Check or stop the warm background qwen4_fast daemon.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


MODEL_ID = "qwen4-35b-a3b"
RELEASE_REPO = "chenwainuo/qwen4_fast"
STATE_DIR = Path.home() / ".qwen4_fast"
STATE_FILE = STATE_DIR / "state.json"
SERVER_FILE = STATE_DIR / "server.json"
SERVER_LOG = STATE_DIR / "server.log"

HARNESS_CHOICES = [
    ("1", "opencode", "OpenCode (Recommended)", "terminal coding agent + new project folder",   "opencode"),
    ("2", "browser",  "Browser Chat UI",        "built-in dark web + mobile PWA, zero installs", None),
    ("3", "api",      "Local API Server Only",  "OpenAI /v1 + Anthropic /v1/messages",           None),
]
CONNECT_TOOLS = ("opencode", "claude", "codex", "pi", "hermes", "openclaude", "cline")
VALID_HARNESSES = {"auto", "opencode", "browser", "api"}
ALL_HARNESSES = VALID_HARNESSES | set(CONNECT_TOOLS) | {"happy"}


# ============================================================================
# Terminal I/O that works even when installer is piped (`curl | bash` / `irm | iex`)
# ============================================================================
_TTY_IN = None


def _open_tty_in():
    global _TTY_IN
    if _TTY_IN is not None:
        return _TTY_IN
    if sys.stdin.isatty():
        _TTY_IN = sys.stdin
        return _TTY_IN
    tty_path = "CONIN$" if os.name == "nt" else "/dev/tty"
    try:
        _TTY_IN = open(tty_path, "r", encoding="utf-8", errors="replace")
        return _TTY_IN
    except OSError:
        return None


def _can_prompt() -> bool:
    if os.environ.get("QWEN4_NONINTERACTIVE") == "1" or os.environ.get("CI") == "true":
        return False
    return _open_tty_in() is not None and sys.stdout.isatty()


def _ask(prompt: str, default: str = "") -> str:
    tty = _open_tty_in()
    if tty is None:
        return default
    try:
        sys.stdout.write(prompt)
        sys.stdout.flush()
        line = tty.readline()
        if not line:
            return default
        val = line.strip()
        return val if val else default
    except (EOFError, KeyboardInterrupt):
        print()
        sys.exit(130)


# ============================================================================
# Persistent state & PATH helpers (Windows + POSIX safe)
# ============================================================================
def _load_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _refresh_tool_path() -> None:
    """Include common user CLI bin locations (npm, local, claude, opencode, cargo)."""
    extra: List[Path] = [
        Path.home() / ".local" / "bin",
        Path.home() / ".opencode" / "bin",
        Path.home() / ".claude" / "bin",
        Path.home() / ".qwen4_fast" / "bin",
    ]
    if os.name == "nt":
        appdata = os.environ.get("APPDATA")
        localapp = os.environ.get("LOCALAPPDATA")
        if appdata:
            extra.append(Path(appdata) / "npm")
        if localapp:
            extra.append(Path(localapp) / "Programs" / "opencode")
    else:
        npm_bin = shutil.which("npm")
        if npm_bin:
            try:
                pref = subprocess.check_output([npm_bin, "prefix", "-g"], text=True, stderr=subprocess.DEVNULL, timeout=4).strip()
                if pref:
                    extra.append(Path(pref) / "bin")
            except Exception:
                pass
    cur = os.environ.get("PATH", "")
    parts = [p for p in cur.split(os.pathsep) if p]
    add = [str(p) for p in extra if p.exists() and str(p) not in parts]
    if add:
        os.environ["PATH"] = os.pathsep.join(add + parts)


def _find_bin(name: str) -> Optional[str]:
    _refresh_tool_path()
    return shutil.which(name)


def _ensure_api_token() -> str:
    st = _load_json(STATE_FILE)
    tok = st.get("phone_api_key")
    if isinstance(tok, str) and len(tok) >= 16:
        return tok
    tok = "sk-qwen4-" + secrets.token_hex(12)
    st["phone_api_key"] = tok
    _save_json(STATE_FILE, st)
    return tok


# ============================================================================
# Phone / LAN / Tailscale IP detection + minimal pure-Python terminal QR code
# ============================================================================
def detect_phone_ip() -> Tuple[str, str]:
    """Return (ip, network_label) preferring Tailscale (100.x.y.z) -> Wi-Fi LAN IP."""
    ts_bin = shutil.which("tailscale")
    if ts_bin:
        try:
            ip = subprocess.check_output([ts_bin, "ip", "-4"], text=True, stderr=subprocess.DEVNULL, timeout=3).strip().splitlines()[0]
            if re.match(r"^\d+\.\d+\.\d+\.\d+$", ip):
                return ip, "Tailscale (works anywhere over 5G/Wi-Fi)"
        except Exception:
            pass
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        if ip and not ip.startswith("127."):
            return ip, "Local Wi-Fi / LAN"
    except Exception:
        pass
    return "127.0.0.1", "Loopback"


def _render_qr_unicode(text: str) -> Optional[str]:
    """Render a compact terminal QR code if `qrcode` or `qrencode` is available."""
    qre = shutil.which("qrencode")
    if qre:
        try:
            return subprocess.check_output([qre, "-t", "UTF8", "-m", "1", text], text=True, stderr=subprocess.DEVNULL, timeout=3)
        except Exception:
            pass
    try:
        import qrcode  # type: ignore
        import io
        qr = qrcode.QRCode(border=1)
        qr.add_data(text)
        qr.make(fit=True)
        buf = io.StringIO()
        qr.print_ascii(out=buf, invert=True)
        return buf.getvalue()
    except Exception:
        return None


def print_phone_access_info(port: int, api_key: str) -> None:
    ip, net_label = detect_phone_ip()
    chat_url = f"http://{ip}:{port}/#token={api_key}"
    v1_url = f"http://{ip}:{port}/v1"
    print(f"\n  Phone / Mobile Access ({net_label}):")
    print(f"    Mobile Web / PWA : {chat_url}")
    print(f"    iOS/Android API  : {v1_url}")
    print(f"    API Key (Bearer) : {api_key}  (required off-localhost; 127.0.0.1 needs no key)")
    print(f"    Model ID         : {MODEL_ID}")
    qr = _render_qr_unicode(chat_url)
    if qr:
        print("    Scan on your phone (or Add to Home Screen):")
        for ln in qr.splitlines():
            print("    " + ln)
    print(
        "    Tip: Works with Safari/Chrome PWA, Enchanted/Pal Chat/ChatBox, Happy Coder (`happy`), "
        "or Hermes Telegram bot (`hermes gateway`)."
    )


# ============================================================================
# Safe Non-Clobbering Project & Harness Scaffolding
# ============================================================================
def resolve_project_dir(raw_name: str, repo_root: Path) -> Path:
    """Create new project sibling to qwen4_fast/ — NEVER scaffold inside the engine repo itself!"""
    cwd = Path.cwd().resolve()
    rr = repo_root.resolve()
    if not raw_name:
        target = (rr.parent / "my-qwen4-app").resolve() if (cwd == rr or rr in cwd.parents) else cwd
        target.mkdir(parents=True, exist_ok=True)
        return target
    expanded = Path(os.path.expanduser(raw_name))
    if expanded.is_absolute():
        target = expanded
    else:
        base = rr.parent if (cwd == rr or rr in cwd.parents) else cwd
        target = (base / expanded).resolve()
    target.mkdir(parents=True, exist_ok=True)
    return target


def _safe_load_json_with_backup(path: Path) -> Dict[str, Any]:
    """Load JSON safely; if user's file is invalid JSON, back up to .bak before returning {}."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as e:
        bak = path.with_name(path.name + ".bak")
        shutil.copy2(path, bak)
        print(f"  WARNING: {path} had invalid JSON ({e}); backed up to {bak} before updating.", flush=True)
        return {}


def _upsert_toml_section(text: str, section_hdr: str, body_lines: List[str]) -> str:
    """Replace an existing [section] block or append cleanly without touching other TOML sections."""
    pattern = re.compile(
        r"(?ms)^" + re.escape(section_hdr) + r"\s*\n.*?(?=^\[|\Z)"
    )
    new_block = section_hdr + "\n" + "\n".join(body_lines) + "\n"
    if pattern.search(text):
        return pattern.sub(new_block + "\n", text, count=1)
    sep = "\n\n" if text.strip() else ""
    return text.rstrip() + sep + "# Managed by qwen4_fast\n" + new_block


def write_harness_config(project_dir: Path, harness: str, base_url: str, ctx_window: int) -> List[str]:
    """Write/merge ONLY the harness config file(s) safely (non-clobbering, with .bak backups)."""
    created: List[str] = []
    root_url = base_url[:-3] if base_url.endswith("/v1") else base_url
    max_out = min(32768, max(4096, ctx_window // 2))
    project_dir.mkdir(parents=True, exist_ok=True)

    if harness == "opencode":
        oc_path = project_dir / "opencode.json"
        oc_cfg = _safe_load_json_with_backup(oc_path)
        oc_cfg.setdefault("$schema", "https://opencode.ai/config.json")
        oc_cfg["model"] = f"qwen4_fast/{MODEL_ID}"
        provs = oc_cfg.setdefault("provider", {})
        if not isinstance(provs, dict):
            provs = {}
            oc_cfg["provider"] = provs
        provs["qwen4_fast"] = {
            "npm": "@ai-sdk/openai-compatible",
            "name": "qwen4_fast (Local Qwen4-35B-A3B)",
            "options": {
                "baseURL": base_url,
                "apiKey": "local",
            },
            "models": {
                MODEL_ID: {
                    "name": "Qwen4-35B-A3B (qwen4_fast)",
                    "reasoning": True,
                    "tool_call": True,
                    "limit": {
                        "context": ctx_window,
                        "output": max_out,
                    },
                }
            },
        }
        oc_path.write_text(json.dumps(oc_cfg, indent=2) + "\n", encoding="utf-8")
        created.append(str(oc_path))

    elif harness == "pi":
        pi_dir = Path.home() / ".pi" / "agent"
        pi_dir.mkdir(parents=True, exist_ok=True)
        models_path = pi_dir / "models.json"
        existing = _safe_load_json_with_backup(models_path)
        existing.setdefault("$schema", "https://pi.dev/schemas/models.schema.json")
        providers = existing.setdefault("providers", {})
        if not isinstance(providers, dict):
            providers = {}
            existing["providers"] = providers
        providers["qwen4_fast"] = {
            "name": "qwen4_fast (Local Qwen4-35B-A3B)",
            "api": "openai-completions",
            "baseUrl": base_url,
            "apiKey": "local",
            "models": [
                {
                    "id": MODEL_ID,
                    "name": "Qwen4-35B-A3B (qwen4_fast)",
                    "reasoning": True,
                    "input": ["text"],
                    "contextWindow": ctx_window,
                    "maxTokens": max_out,
                    "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                }
            ],
        }
        models_path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")
        created.append(str(models_path))

    elif harness in ("claude", "happy"):
        # Project-local .claude/settings.local.json -> native Day-2 `claude` works with ZERO wrapper!
        claude_dir = project_dir / ".claude"
        claude_dir.mkdir(parents=True, exist_ok=True)
        settings_p = claude_dir / "settings.local.json"
        cfg = _safe_load_json_with_backup(settings_p)
        env_blk = cfg.setdefault("env", {})
        if not isinstance(env_blk, dict):
            env_blk = {}
            cfg["env"] = env_blk
        env_blk.update({
            "ANTHROPIC_BASE_URL": root_url,
            "ANTHROPIC_AUTH_TOKEN": "local",
            "ANTHROPIC_MODEL": MODEL_ID,
            "ANTHROPIC_SMALL_FAST_MODEL": MODEL_ID,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": MODEL_ID,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": MODEL_ID,
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
            "CLAUDE_CODE_TOTAL_TOKENS_REMINDER": "off",
            "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(ctx_window),
            "API_TIMEOUT_MS": "600000",
        })
        settings_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        created.append(str(settings_p))

        # Seed hasCompletedOnboarding=true in ~/.claude.json only if missing (avoids cloud OAuth wall)
        user_claude = Path.home() / ".claude.json"
        if not user_claude.exists():
            user_claude.write_text(json.dumps({"hasCompletedOnboarding": True}, indent=2) + "\n", encoding="utf-8")
            created.append(str(user_claude))
        else:
            uc = _safe_load_json_with_backup(user_claude)
            if not uc.get("hasCompletedOnboarding"):
                uc["hasCompletedOnboarding"] = True
                user_claude.write_text(json.dumps(uc, indent=2) + "\n", encoding="utf-8")
                created.append(str(user_claude))

    elif harness == "codex":
        # Non-clobbering: add [model_providers.qwen4_fast] + [profiles.qwen4_fast] in ~/.codex/config.toml
        # WITHOUT hijacking global root model_provider, and set project-local .codex/config.toml!
        codex_dir = Path.home() / ".codex"
        codex_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = codex_dir / "config.toml"
        txt = cfg_path.read_text(encoding="utf-8") if cfg_path.exists() else ""
        txt = _upsert_toml_section(txt, "[model_providers.qwen4_fast]", [
            'name = "qwen4_fast (Local Qwen4-35B-A3B)"',
            f'base_url = "{base_url}"',
            'wire_api = "responses"',
            'stream_idle_timeout_ms = 1200000',
        ])
        txt = _upsert_toml_section(txt, "[profiles.qwen4_fast]", [
            f'model = "{MODEL_ID}"',
            'model_provider = "qwen4_fast"',
        ])
        cfg_path.write_text(txt, encoding="utf-8")
        created.append(str(cfg_path))

        proj_codex = project_dir / ".codex"
        proj_codex.mkdir(parents=True, exist_ok=True)
        proj_cfg = proj_codex / "config.toml"
        proj_txt = proj_cfg.read_text(encoding="utf-8") if proj_cfg.exists() else ""
        if "profile =" not in proj_txt:
            proj_cfg.write_text('profile = "qwen4_fast"\n' + proj_txt, encoding="utf-8")
            created.append(str(proj_cfg))

    elif harness == "hermes":
        hermes_dir = Path.home() / ".hermes"
        hermes_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = hermes_dir / "config.yaml"
        if not cfg_path.exists():
            cfg_path.write_text(
                "# Generated by qwen4_fast\n"
                "model:\n"
                f"  default: {MODEL_ID}\n"
                "  provider: custom\n"
                f"  base_url: {base_url}\n"
                "  api_key: local\n",
                encoding="utf-8",
            )
            created.append(str(cfg_path))
        else:
            # Safe backup + update only the top-level `model:` block while preserving gateway/telegram keys!
            bak = cfg_path.with_name("config.yaml.bak")
            shutil.copy2(cfg_path, bak)
            raw = cfg_path.read_text(encoding="utf-8")
            model_block = (
                "model:\n"
                f"  default: {MODEL_ID}\n"
                "  provider: custom\n"
                f"  base_url: {base_url}\n"
                "  api_key: local\n"
            )
            if re.search(r"(?m)^model:\s*$", raw):
                updated = re.sub(r"(?ms)^model:\s*\n(?:[ \t]+.*\n)*", model_block, raw, count=1)
            else:
                updated = raw.rstrip() + "\n\n" + model_block
            cfg_path.write_text(updated, encoding="utf-8")
            created.append(f"{cfg_path} (backup -> {bak.name})")

    elif harness == "openclaude":
        env_path = project_dir / ".env.qwen4_fast"
        env_path.write_text(
            f"OPENAI_BASE_URL={base_url}\n"
            "OPENAI_API_KEY=local\n"
            f"OPENAI_MODEL={MODEL_ID}\n"
            f"ANTHROPIC_BASE_URL={root_url}\n"
            "ANTHROPIC_AUTH_TOKEN=local\n",
            encoding="utf-8",
        )
        created.append(str(env_path))

    elif harness in ("cline", "api"):
        guide = project_dir / "CLIENT_SETUP.txt"
        guide.write_text(
            "=== qwen4_fast Local Endpoints ===\n"
            f"OpenAI / Cline / Cursor Base URL : {base_url}\n"
            f"Anthropic (/v1/messages) Base URL: {root_url}\n"
            "API Key                          : local\n"
            f"Model ID                         : {MODEL_ID}\n"
            f"Context Window                   : {ctx_window:,} tokens\n\n"
            "VS Code Cline:\n"
            "  API Provider -> OpenAI Compatible\n"
            f"  Base URL     -> {base_url}\n"
            "  API Key      -> local\n"
            f"  Model ID     -> {MODEL_ID}\n",
            encoding="utf-8",
        )
        created.append(str(guide))

    return created


def scaffold_project_files(project_dir: Path, harness: str, base_url: str, ctx_window: int) -> List[str]:
    """Initialize git + starter docs + safe, non-clobbering harness config files."""
    created: List[str] = []

    if not (project_dir / ".git").exists() and shutil.which("git"):
        subprocess.run(["git", "init", "-q"], cwd=str(project_dir), check=False)
        created.append(".git/")

    readme = project_dir / "README.md"
    if not readme.exists():
        readme.write_text(
            f"# {project_dir.name}\n\n"
            f"Scaffolded with [qwen4_fast](https://github.com/chenwainuo/qwen4_fast) "
            f"(local `Qwen4-35B-A3B` at `{base_url}`).\n",
            encoding="utf-8",
        )
        created.append("README.md")

    agents_md = project_dir / "AGENTS.md"
    if not agents_md.exists():
        agents_md.write_text(
            f"# {project_dir.name} — Agent Instructions\n\n"
            "- Keep changes minimal, clean, and verified with tests before finishing.\n"
            "- Prefer standard library and lightweight dependencies unless requested.\n"
            f"- Local inference server: `{base_url}` (`{MODEL_ID}`, `{ctx_window:,}` ctx).\n",
            encoding="utf-8",
        )
        created.append("AGENTS.md")

    for p_str in write_harness_config(project_dir, harness, base_url, ctx_window):
        try:
            rel = str(Path(p_str).relative_to(project_dir))
            created.append(rel)
        except Exception:
            created.append(p_str)

    return created


# ============================================================================
# CLI Tool Installation (Windows npm.cmd safe + zero-Node fallbacks)
# ============================================================================
def _install_spec(harness: str) -> Optional[Tuple[str, str, str]]:
    """Return (bin_name, human_label, manual_hint)."""
    specs = {
        "claude":     ("claude",     "Claude Code",   "curl -fsSL https://claude.ai/install.sh | bash  (or npm i -g @anthropic-ai/claude-code)"),
        "codex":      ("codex",      "Codex CLI",     "npm install -g @openai/codex"),
        "opencode":   ("opencode",   "OpenCode",      "curl -fsSL https://opencode.ai/install | bash  (or npm i -g opencode-ai)"),
        "pi":         ("pi",         "Pi",            "npm install -g @earendil-works/pi-coding-agent"),
        "hermes":     ("hermes",     "Hermes Agent",  "curl -fsSL https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.sh | bash"),
        "openclaude": ("openclaude", "OpenClaude",    "npm install -g @gitlawb/openclaude"),
        "happy":      ("happy",      "Happy Coder",   "npm install -g happy-coder"),
    }
    return specs.get(harness)


def ensure_harness_installed(harness: str, auto_install: Optional[bool] = None) -> Optional[str]:
    """Return resolved executable path for harness, optionally auto-installing it cleanly."""
    spec = _install_spec(harness)
    if not spec:
        return None
    bin_name, label, manual_hint = spec
    found = _find_bin(bin_name)
    if found:
        return found

    if auto_install is False:
        return None
    if auto_install is None:
        if not _can_prompt():
            return None
        ans = _ask(f"  `{bin_name}` ({label}) is not installed yet. Install now? [Y/n]: ", "y").lower()
        if ans not in ("y", "yes"):
            print(f"  Skipped install. You can install anytime with: {manual_hint}")
            return None

    npm_bin = _find_bin("npm")
    curl_bin = _find_bin("curl")
    bash_bin = _find_bin("bash")
    cmd: Optional[List[str]] = None
    use_shell = False

    if harness == "claude":
        if os.name != "nt" and curl_bin and bash_bin:
            cmd = [bash_bin, "-c", "curl -fsSL https://claude.ai/install.sh | bash"]
        elif npm_bin:
            cmd = [npm_bin, "install", "-g", "@anthropic-ai/claude-code"]
    elif harness == "opencode":
        if os.name != "nt" and curl_bin and bash_bin:
            cmd = [bash_bin, "-c", "curl -fsSL https://opencode.ai/install | bash"]
        elif npm_bin:
            cmd = [npm_bin, "install", "-g", "opencode-ai"]
    elif harness == "codex" and npm_bin:
        cmd = [npm_bin, "install", "-g", "@openai/codex"]
    elif harness == "pi" and npm_bin:
        cmd = [npm_bin, "install", "-g", "@earendil-works/pi-coding-agent"]
    elif harness == "openclaude" and npm_bin:
        cmd = [npm_bin, "install", "-g", "@gitlawb/openclaude"]
    elif harness == "happy" and npm_bin:
        cmd = [npm_bin, "install", "-g", "happy-coder"]
    elif harness == "hermes" and os.name != "nt" and curl_bin and bash_bin:
        cmd = [bash_bin, "-c", "curl -fsSL https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.sh | bash"]

    if not cmd:
        print(f"  Cannot auto-install `{bin_name}` (missing Node.js/npm). Install manually:\n    {manual_hint}", flush=True)
        return None

    print(f"  Installing {label}...", flush=True)
    res = subprocess.run(cmd, shell=use_shell, check=False)
    if res.returncode != 0:
        print(f"  WARNING: Installer returned exit code {res.returncode}. Manual command:\n    {manual_hint}", flush=True)
        return None
    return _find_bin(bin_name)


# ============================================================================
# Warm Detached Server Daemon Management (Ctrl+C safe!)
# ============================================================================
def probe_qwen4_health(host: str, port: int, timeout: float = 1.5) -> Tuple[str, Dict[str, Any]]:
    """
    Probe http://<host>:<port>/health.
    Returns ('qwen4_fast', data), ('other', {}), or ('free', {}).
    """
    check_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{check_host}:{port}/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status == 200:
                try:
                    data = json.loads(resp.read().decode("utf-8"))
                    if isinstance(data, dict) and data.get("service") == "qwen4_fast":
                        return "qwen4_fast", data
                except Exception:
                    pass
                return "other", {}
            return "other", {}
    except urllib.error.HTTPError:
        return "other", {}
    except Exception:
        # Also verify TCP connect in case another non-HTTP service owns the port
        try:
            with socket.create_connection((check_host, port), timeout=0.4):
                return "other", {}
        except OSError:
            return "free", {}


def find_free_port(host: str, start_port: int) -> int:
    for p in range(start_port, start_port + 20):
        st, _ = probe_qwen4_health(host, p, timeout=0.6)
        if st == "free":
            return p
    return start_port


def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def stop_daemon() -> None:
    info = _load_json(SERVER_FILE)
    pid = int(info.get("pid") or 0)
    port = int(info.get("port") or 8080)
    if not pid:
        st, data = probe_qwen4_health("127.0.0.1", port)
        if st == "qwen4_fast" and data.get("pid"):
            pid = int(data["pid"])
    if not pid or not _is_pid_alive(pid):
        SERVER_FILE.unlink(missing_ok=True)
        print("No running qwen4_fast server daemon found.")
        return
    print(f"Stopping qwen4_fast server daemon (PID {pid}, port {port})...")
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            os.killpg(pid, signal.SIGTERM)
            for _ in range(30):
                if not _is_pid_alive(pid):
                    break
                time.sleep(0.2)
            if _is_pid_alive(pid):
                os.killpg(pid, signal.SIGKILL)
    except Exception as e:
        print(f"Warning while stopping PID {pid}: {e}")
    SERVER_FILE.unlink(missing_ok=True)
    print("✓ Stopped and freed GPU memory.")


def _binary_supports_sampling(bin_path: Path) -> bool:
    """Instant (<5 ms), zero-subprocess check for GEN_S lossless sampling support in native engine binary."""
    try:
        if not bin_path.is_file():
            return False
        overlap = b""
        with open(bin_path, "rb") as f:
            while True:
                chunk = f.read(4 * 1024 * 1024)
                if not chunk:
                    break
                buf = overlap + chunk
                if b"GEN_S" in buf:
                    return True
                overlap = buf[-16:]
        return False
    except OSError:
        return False


def _fmt_uptime(sec: float) -> str:
    s = max(0, int(sec))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    if m > 0:
        return f"{m}m {s:02d}s"
    return f"{s}s"


def probe_qwen4_telemetry(host: str, port: int, timeout: float = 1.5) -> Dict[str, Any]:
    """Fetch live telemetry JSON from http://<host>:<port>/v1/telemetry, or {} if unavailable."""
    check_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    url = f"http://{check_host}:{port}/v1/telemetry"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                return data if isinstance(data, dict) else {}
    except Exception:
        pass
    return {}


def _format_vram_line(telem: Dict[str, Any]) -> str:
    used = telem.get("vram_used_mb")
    if used is None:
        used = telem.get("gpu_vram_used_mb")
    total = telem.get("vram_total_mb")
    if total is None:
        total = telem.get("gpu_vram_total_mb")
    if used is None or total is None or total <= 0:
        return ""
    pct = 100.0 * float(used) / float(total)
    mem_lbl = "Unified RAM" if telem.get("memory_type") == "unified" else "VRAM"
    extra: List[str] = []
    if telem.get("gpu_util_pct") is not None:
        extra.append(f"util {telem['gpu_util_pct']}%")
    if telem.get("gpu_temp_c") is not None:
        extra.append(f"{telem['gpu_temp_c']}°C")
    suffix = f" ({', '.join(extra)})" if extra else ""
    return f"{used / 1024:.2f} / {total / 1024:.2f} GiB {mem_lbl} ({pct:.0f}%){suffix}"


def show_daemon_status(port_override: Optional[int] = None) -> None:
    info = _load_json(SERVER_FILE)
    port = int(port_override or info.get("port") or 8080)
    st, data = probe_qwen4_health("127.0.0.1", port)
    if st != "qwen4_fast":
        print(f"qwen4_fast server daemon is NOT running (checked port {port}). Start anytime with: qwen4")
        return

    telem = probe_qwen4_telemetry("127.0.0.1", port)
    backend = telem.get("backend") or data.get("backend", "unknown")
    max_seq = telem.get("max_seq") or data.get("max_seq", "?")
    mode = telem.get("mode") or data.get("mode") or "hybrid"
    pid = telem.get("pid") or data.get("pid") or info.get("pid", "?")
    sampling_on = telem.get("sampling_enabled")
    if sampling_on is None:
        sampling_on = data.get("sampling_enabled")
    if sampling_on is True:
        samp_str = "enabled (GEN_S)"
    elif sampling_on is False:
        samp_str = "disabled (greedy)"
    else:
        samp_str = "unknown"

    lines = [
        "✓ qwen4_fast daemon is RUNNING",
        f"  URL      : http://127.0.0.1:{port} (API: /v1, /v1/messages, /v1/responses, /v1/telemetry)",
        f"  Backend  : {backend}",
    ]
    vram_str = _format_vram_line(telem)
    if vram_str:
        lines.append(f"  Memory   : {vram_str}")
    ctx_str = f"{int(max_seq):,} tokens" if isinstance(max_seq, int) else f"{max_seq} tokens"
    lines.append(f"  Context  : {ctx_str} · mode={mode}")
    lines.append(f"  Sampling : {samp_str}")
    if telem:
        req_total = int(telem.get("requests_total", 0))
        req_active = int(telem.get("active_requests", 0))
        uptime = _fmt_uptime(float(telem.get("uptime_sec", 0.0)))
        lines.append(f"  Requests : {req_total} total ({req_active} active) · uptime {uptime}")
        last_dec = float(telem.get("last_decode_tps", 0.0))
        last_pre = float(telem.get("last_prefill_tps", 0.0))
        last_acc = float(telem.get("last_avg_accept", 1.0))
        if req_total > 0 or last_dec > 0:
            lp = int(telem.get("last_prompt_tokens", 0))
            lc = int(telem.get("last_completion_tokens", 0))
            fr = telem.get("last_finish_reason") or "ok"
            lines.append(
                f"  Last Gen : {last_dec:.1f} tok/s decode · {last_pre:.0f} tok/s prefill · "
                f"{last_acc:.2f}× accept ({lp}→{lc} tok, {fr})"
            )
    lines.append(f"  PID      : {pid}")
    lines.append(f"  Log      : {SERVER_LOG}")
    print("\n".join(lines))


def start_or_reuse_daemon(
    serve_script: Path,
    models_dir: str,
    track: str,
    prec_flag: str,
    host: str,
    port: int,
    api_key: str,
) -> Tuple[int, Dict[str, Any], bool]:
    """
    Reuse an already-warm qwen4_fast server if present; otherwise spawn a detached daemon
    (start_new_session=True / CREATE_NEW_PROCESS_GROUP so Ctrl+C in harnesses NEVER kills it!)
    and stream live loading progress until /health returns 200.
    Returns (active_port, health_data, started_new).
    """
    st, data = probe_qwen4_health(host, port)
    if st == "qwen4_fast":
        print(f"  ✓ Reusing warm qwen4_fast server on http://127.0.0.1:{port} ({data.get('backend', 'ready')})", flush=True)
        return port, data, False

    if st == "other":
        new_port = find_free_port(host, port + 1)
        print(f"  Port {port} is busy (another process) — switching cleanly to port {new_port}.", flush=True)
        port = new_port

    serve_cmd = [
        sys.executable,
        str(serve_script),
        "--models-dir", models_dir,
        "--track", track,
        "--host", host,
        "--port", str(port),
    ]
    if prec_flag in ("--fp4", "--fp6"):
        serve_cmd.append(prec_flag)
    if api_key:
        serve_cmd.extend(["--api-key", api_key])

    STATE_DIR.mkdir(parents=True, exist_ok=True)
    log_f = open(SERVER_LOG, "w", encoding="utf-8")
    popen_kw: Dict[str, Any] = {
        "stdout": log_f,
        "stderr": subprocess.STDOUT,
        "stdin": subprocess.DEVNULL,
    }
    if os.name == "nt":
        popen_kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "DETACHED_PROCESS", 0)
    else:
        popen_kw["start_new_session"] = True

    print(f"  Starting local Qwen4-35B-A3B engine on http://127.0.0.1:{port} (streaming boot log)...", flush=True)
    proc = subprocess.Popen(serve_cmd, **popen_kw)

    # Stream live loading lines from SERVER_LOG while waiting for /health
    t0 = time.monotonic()
    last_pos = 0
    while time.monotonic() - t0 < 240.0:
        # Print any new log lines so the user never stares at a frozen screen!
        try:
            with open(SERVER_LOG, "r", encoding="utf-8", errors="replace") as rf:
                rf.seek(last_pos)
                chunk = rf.read()
                if chunk:
                    last_pos = rf.tell()
                    for ln in chunk.splitlines():
                        s = ln.strip()
                        if s and not s.startswith("[http]"):
                            print(f"    {s}", flush=True)
        except Exception:
            pass

        if proc.poll() is not None:
            log_f.close()
            tail = "\n".join(SERVER_LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
            sys.exit(f"\nERROR: qwen4_fast server exited during boot (code {proc.returncode}). Log ({SERVER_LOG}):\n{tail}")

        cur_st, cur_data = probe_qwen4_health(host, port, timeout=1.0)
        if cur_st == "qwen4_fast":
            log_f.close()
            _save_json(SERVER_FILE, {
                "pid": int(cur_data.get("pid") or proc.pid),
                "port": port,
                "host": host,
                "track": cur_data.get("track", track),
                "max_seq": int(cur_data.get("max_seq") or 65536),
                "models_dir": models_dir,
                "api_key": api_key,
            })
            return port, cur_data, True
        time.sleep(0.4)

    log_f.close()
    tail = "\n".join(SERVER_LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
    sys.exit(f"\nERROR: Timed out after 240s waiting for server on port {port}. Last log lines ({SERVER_LOG}):\n{tail}")


# ============================================================================
# Interactive Up-Front Choice Collector (8 seconds, zero later prompts!)
# ============================================================================
def collect_choices_interactive(
    default_harness: str = "auto",
    default_project: str = "",
    default_phone: bool = False,
    allow_install_now: bool = True,
) -> Dict[str, Any]:
    prev = _load_json(STATE_FILE)
    prev_h = prev.get("harness", "opencode")
    if prev_h not in ("opencode", "browser", "api"):
        prev_h = "opencode"
    prev_proj = prev.get("project_dir", "")

    harness = default_harness
    project_raw = default_project
    phone = default_phone
    install_cli = True

    if harness == "auto":
        if not _can_prompt():
            harness = "browser"
        else:
            print("\nHow would you like to start with local Qwen4-35B-A3B?", flush=True)
            default_num = "1"
            for num, key, label, desc, bname in HARNESS_CHOICES:
                if key == prev_h:
                    default_num = num
                tag = ""
                if bname:
                    tag = "  [installed ✓]" if _find_bin(bname) else ""
                print(f"  [{num}] {label:<24s} ({desc}){tag}", flush=True)
            choice = _ask(f"\nChoose [1-3] (default {default_num}): ", default_num).lower()
            by_num = {num: key for num, key, _, _, _ in HARNESS_CHOICES}
            harness = by_num.get(choice, choice if choice in VALID_HARNESSES else by_num[default_num])

    if harness == "opencode":
        if not project_raw and _can_prompt():
            default_hint = prev_proj if prev_proj else "my-qwen4-app"
            project_raw = _ask(f"Project folder name or path (default: {default_hint}): ", default_hint)

    # Install OpenCode RIGHT NOW (before downloading 25-42 GiB weights!) if interactive
    if allow_install_now and harness == "opencode":
        if not _find_bin("opencode"):
            if _can_prompt():
                ans = _ask("`opencode` isn't installed yet. Auto-install OpenCode now? [Y/n]: ", "y").lower()
                install_cli = ans in ("y", "yes")
            if install_cli:
                ensure_harness_installed("opencode", auto_install=True)

    if not phone and _can_prompt():
        p_ans = _ask("Also enable Phone / LAN / Tailscale QR access? [y/N]: ", "n").lower()
        phone = p_ans in ("y", "yes")

    return {
        "harness": harness,
        "project": project_raw,
        "phone": phone,
        "install_cli": install_cli,
    }


def launch_harness_session(
    harness: str,
    project_dir: Path,
    port: int,
    health_data: Dict[str, Any],
    phone: bool,
    api_key: str,
) -> None:
    base_url = f"http://127.0.0.1:{port}/v1"
    root_url = f"http://127.0.0.1:{port}"
    ctx_window = int(health_data.get("max_seq") or 65536)

    if harness == "browser":
        print(f"\n=== qwen4_fast Browser Chat ready at {root_url} ===", flush=True)
        if phone and api_key:
            print_phone_access_info(port, api_key)
        elif os.environ.get("SSH_CONNECTION"):
            print(f"  SSH tunnel from your laptop: ssh -NL {port}:127.0.0.1:{port} <user>@<host>", flush=True)
        can_open = (sys.platform in ("darwin", "win32")) or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        if can_open:
            import webbrowser
            webbrowser.open(root_url)
        print(f"  Daemon stays warm in background (stop anytime with: qwen4 stop · logs: {SERVER_LOG})", flush=True)
        return

    created = scaffold_project_files(project_dir, harness, base_url, ctx_window)
    print(f"\n=== Project ready: {project_dir} ===", flush=True)
    if created:
        print(f"  Configured: {', '.join(created)}", flush=True)
    print(f"  Local API : {base_url} (context={ctx_window:,} tok)", flush=True)
    if phone and api_key:
        print_phone_access_info(port, api_key)

    if harness in ("api", "cline"):
        print(
            f"\n  Server is warm at {root_url} (OpenAI /v1 · Anthropic /v1/messages · OpenAI /v1/responses).\n"
            f"  Use `qwen4 status` to inspect or `qwen4 stop` to free GPU memory.",
            flush=True,
        )
        return

    bin_path = ensure_harness_installed(harness, auto_install=None)
    if not bin_path:
        print(
            f"\n  Server is running at {base_url}. Install `{harness}` and run it inside {project_dir} anytime!",
            flush=True,
        )
        return

    env = os.environ.copy()
    if harness in ("claude", "happy"):
        env.pop("ANTHROPIC_API_KEY", None)
        env["ANTHROPIC_BASE_URL"] = root_url
        env["ANTHROPIC_AUTH_TOKEN"] = "local"
        env["ANTHROPIC_MODEL"] = MODEL_ID
        env["ANTHROPIC_SMALL_FAST_MODEL"] = MODEL_ID
        env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = MODEL_ID
        env["ANTHROPIC_DEFAULT_SONNET_MODEL"] = MODEL_ID
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        env["API_TIMEOUT_MS"] = "600000"
        launch_cmd = [bin_path] if harness == "happy" else [bin_path, "--model", MODEL_ID]
    elif harness == "codex":
        launch_cmd = [bin_path, "-p", "qwen4_fast"]
    elif harness == "opencode":
        launch_cmd = [bin_path]
    elif harness == "pi":
        launch_cmd = [bin_path, "--provider", "qwen4_fast", "--model", MODEL_ID]
    elif harness == "hermes":
        launch_cmd = [bin_path, "-m", MODEL_ID]
    elif harness == "openclaude":
        env["OPENAI_BASE_URL"] = base_url
        env["OPENAI_API_KEY"] = "local"
        env["OPENAI_MODEL"] = MODEL_ID
        launch_cmd = [bin_path]
    else:
        return

    print(f"\n  Launching {harness} in {project_dir} (Ctrl+C inside {harness} will NOT stop the server)...\n", flush=True)
    try:
        subprocess.run(launch_cmd, cwd=str(project_dir), env=env, check=False)
    except KeyboardInterrupt:
        pass
    print(
        f"\n  Exited {harness}. Local Qwen4 server is still warm on http://127.0.0.1:{port}!\n"
        f"  Re-enter instantly: `qwen4` (or `cd {project_dir} && {Path(bin_path).name}`)\n"
        f"  Free GPU memory   : `qwen4 stop`",
        flush=True,
    )


# ============================================================================
# Day-2 CLI Commands: `qwen4 connect`, `qwen4 doctor`, `qwen4 update`
# ============================================================================
def _connect_preview_spec(
    tool: str,
    target_dir: Path,
    base_url: str,
    ctx_window: int,
) -> Tuple[List[str], str, str, str]:
    """Return (target_paths, config_preview, launch_cmd, protocol_desc) for `qwen4 connect <tool>`."""
    root_url = base_url[:-3] if base_url.endswith("/v1") else base_url
    max_out = min(32768, max(4096, ctx_window // 2))

    if tool == "opencode":
        cfg = {
            "$schema": "https://opencode.ai/config.json",
            "model": f"qwen4_fast/{MODEL_ID}",
            "provider": {
                "qwen4_fast": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "qwen4_fast (Local Qwen4-35B-A3B)",
                    "options": {"baseURL": base_url, "apiKey": "local"},
                    "models": {
                        MODEL_ID: {
                            "name": "Qwen4-35B-A3B (qwen4_fast)",
                            "reasoning": True,
                            "tool_call": True,
                            "limit": {"context": ctx_window, "output": max_out},
                        }
                    },
                }
            },
        }
        return (
            [str(target_dir / "opencode.json")],
            json.dumps(cfg, indent=2),
            f'cd "{target_dir}" && opencode',
            "OpenAI Chat Completions (/v1/chat/completions)",
        )

    if tool == "claude":
        cfg = {
            "env": {
                "ANTHROPIC_BASE_URL": root_url,
                "ANTHROPIC_AUTH_TOKEN": "local",
                "ANTHROPIC_MODEL": MODEL_ID,
                "ANTHROPIC_SMALL_FAST_MODEL": MODEL_ID,
                "ANTHROPIC_DEFAULT_HAIKU_MODEL": MODEL_ID,
                "ANTHROPIC_DEFAULT_SONNET_MODEL": MODEL_ID,
                "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
                "CLAUDE_CODE_ATTRIBUTION_HEADER": "0",
                "CLAUDE_CODE_TOTAL_TOKENS_REMINDER": "off",
                "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
                "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(ctx_window),
                "API_TIMEOUT_MS": "600000",
            }
        }
        return (
            [str(target_dir / ".claude" / "settings.local.json"), str(Path.home() / ".claude.json")],
            json.dumps(cfg, indent=2),
            f'cd "{target_dir}" && claude --model {MODEL_ID}',
            "Anthropic Messages API (/v1/messages)",
        )

    if tool == "codex":
        toml_preview = (
            "# ~/.codex/config.toml (non-clobbering upsert)\n"
            "[model_providers.qwen4_fast]\n"
            'name = "qwen4_fast (Local Qwen4-35B-A3B)"\n'
            f'base_url = "{base_url}"\n'
            'wire_api = "responses"\n'
            'stream_idle_timeout_ms = 1200000\n\n'
            "[profiles.qwen4_fast]\n"
            f'model = "{MODEL_ID}"\n'
            'model_provider = "qwen4_fast"\n\n'
            f"# {target_dir / '.codex' / 'config.toml'}\n"
            'profile = "qwen4_fast"'
        )
        return (
            [str(Path.home() / ".codex" / "config.toml"), str(target_dir / ".codex" / "config.toml")],
            toml_preview,
            f'cd "{target_dir}" && codex -p qwen4_fast',
            "OpenAI Responses API (/v1/responses)",
        )

    if tool == "pi":
        cfg = {
            "$schema": "https://pi.dev/schemas/models.schema.json",
            "providers": {
                "qwen4_fast": {
                    "name": "qwen4_fast (Local Qwen4-35B-A3B)",
                    "api": "openai-completions",
                    "baseUrl": base_url,
                    "apiKey": "local",
                    "models": [
                        {
                            "id": MODEL_ID,
                            "name": "Qwen4-35B-A3B (qwen4_fast)",
                            "reasoning": True,
                            "input": ["text"],
                            "contextWindow": ctx_window,
                            "maxTokens": max_out,
                            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                        }
                    ],
                }
            },
        }
        return (
            [str(Path.home() / ".pi" / "agent" / "models.json")],
            json.dumps(cfg, indent=2),
            f"pi --provider qwen4_fast --model {MODEL_ID}",
            "OpenAI Chat Completions (/v1/chat/completions)",
        )

    if tool == "hermes":
        yaml_preview = (
            "model:\n"
            f"  default: {MODEL_ID}\n"
            "  provider: custom\n"
            f"  base_url: {base_url}\n"
            "  api_key: local"
        )
        return (
            [str(Path.home() / ".hermes" / "config.yaml")],
            yaml_preview,
            f"hermes -m {MODEL_ID}",
            "OpenAI Chat Completions (/v1/chat/completions)",
        )

    if tool == "openclaude":
        env_preview = (
            f"OPENAI_BASE_URL={base_url}\n"
            "OPENAI_API_KEY=local\n"
            f"OPENAI_MODEL={MODEL_ID}\n"
            f"ANTHROPIC_BASE_URL={root_url}\n"
            "ANTHROPIC_AUTH_TOKEN=local"
        )
        return (
            [str(target_dir / ".env.qwen4_fast")],
            env_preview,
            f'cd "{target_dir}" && set -a && source .env.qwen4_fast && set +a && openclaude',
            "OpenAI (/v1/chat/completions) + Anthropic (/v1/messages)",
        )

    # cline
    guide_preview = (
        "VS Code Cline Settings:\n"
        "  API Provider : OpenAI Compatible\n"
        f"  Base URL     : {base_url}\n"
        "  API Key      : local\n"
        f"  Model ID     : {MODEL_ID}\n"
        f"  Context      : {ctx_window:,} tokens"
    )
    return (
        [str(target_dir / "CLIENT_SETUP.txt")],
        guide_preview,
        f"Open VS Code -> Cline -> API Provider: OpenAI Compatible -> Base URL: {base_url}",
        "OpenAI Chat Completions (/v1/chat/completions)",
    )


def _post_json(url: str, payload: Dict[str, Any], headers: Optional[Dict[str, str]] = None, timeout: float = 90.0) -> Tuple[int, Dict[str, Any], float]:
    hdrs = {"Content-Type": "application/json", "Authorization": "Bearer local"}
    if headers:
        hdrs.update(headers)
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=raw, headers=hdrs, method="POST")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            dt = time.perf_counter() - t0
            body = json.loads(resp.read().decode("utf-8"))
            return resp.status, (body if isinstance(body, dict) else {}), dt
    except urllib.error.HTTPError as e:
        dt = time.perf_counter() - t0
        try:
            body = json.loads(e.read().decode("utf-8"))
        except Exception:
            body = {"error": str(e)}
        return e.code, (body if isinstance(body, dict) else {"error": str(body)}), dt


def _run_connect_check(tool: str, port: int) -> bool:
    """Verify /health and run 1-prompt + 1-tool-call live smoke checks against the tool's native endpoint."""
    root_url = f"http://127.0.0.1:{port}"
    print(f"\n=== qwen4 connect {tool} --check ({root_url}) ===", flush=True)

    st, health = probe_qwen4_health("127.0.0.1", port, timeout=2.0)
    if st != "qwen4_fast":
        print(f"  [FAIL] /health unreachable at {root_url}/health (status={st})", flush=True)
        print("         Start the local server first with: qwen4", flush=True)
        return False
    print(
        f"  [PASS] /health          : ok ({health.get('backend', 'ready')}, max_seq={health.get('max_seq', '?')})",
        flush=True,
    )

    all_ok = True
    if tool == "claude":
        endpoint = f"{root_url}/v1/messages"
        extra_hdrs = {"x-api-key": "local", "anthropic-version": "2023-06-01"}
        prompt_payload = {
            "model": MODEL_ID,
            "max_tokens": 64,
            "temperature": 0,
            "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "Reply with exactly OK."}],
        }
        tool_payload = {
            "model": MODEL_ID,
            "max_tokens": 128,
            "temperature": 0,
            "thinking": {"type": "disabled"},
            "tools": [{
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "input_schema": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }],
            "messages": [{"role": "user", "content": "Call get_weather for Tokyo."}],
        }
    elif tool == "codex":
        endpoint = f"{root_url}/v1/responses"
        extra_hdrs = {}
        prompt_payload = {
            "model": MODEL_ID,
            "max_output_tokens": 64,
            "temperature": 0,
            "reasoning_effort": "off",
            "input": "Reply with exactly OK.",
        }
        tool_payload = {
            "model": MODEL_ID,
            "max_output_tokens": 128,
            "temperature": 0,
            "reasoning_effort": "off",
            "tools": [{
                "type": "function",
                "name": "get_weather",
                "description": "Get the current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            }],
            "input": "Call get_weather for Tokyo.",
        }
    else:
        endpoint = f"{root_url}/v1/chat/completions"
        extra_hdrs = {}
        prompt_payload = {
            "model": MODEL_ID,
            "max_tokens": 64,
            "temperature": 0,
            "reasoning_effort": "off",
            "messages": [{"role": "user", "content": "Reply with exactly OK."}],
        }
        tool_payload = {
            "model": MODEL_ID,
            "max_tokens": 128,
            "temperature": 0,
            "reasoning_effort": "off",
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
            }],
            "messages": [{"role": "user", "content": "Call get_weather for Tokyo."}],
        }

    def _extract_tps(resp_obj: Dict[str, Any], out_toks: int, dt_sec: float) -> float:
        timings = resp_obj.get("timings")
        if isinstance(timings, dict) and timings.get("decode_tokens_per_second"):
            return float(timings["decode_tokens_per_second"])
        telem = probe_qwen4_telemetry("127.0.0.1", port, timeout=1.0)
        if telem.get("last_decode_tps"):
            return float(telem["last_decode_tps"])
        return (out_toks / max(1e-6, dt_sec)) if out_toks > 0 else 0.0

    # 1. Prompt smoke check
    try:
        code, resp, dt = _post_json(endpoint, prompt_payload, headers=extra_hdrs)
        if code != 200:
            print(f"  [FAIL] Prompt smoke     : HTTP {code} ({dt * 1000:.0f} ms) — {resp}", flush=True)
            all_ok = False
        else:
            if tool == "claude":
                text_out = " ".join(b.get("text", "") for b in (resp.get("content") or []) if isinstance(b, dict) and b.get("type") == "text").strip()
                out_toks = int((resp.get("usage") or {}).get("output_tokens") or 0)
            elif tool == "codex":
                text_out = str(resp.get("output_text") or "").strip()
                out_toks = int((resp.get("usage") or {}).get("output_tokens") or 0)
            else:
                msg = ((resp.get("choices") or [{}])[0].get("message") or {})
                text_out = str(msg.get("content") or "").strip()
                out_toks = int((resp.get("usage") or {}).get("completion_tokens") or 0)
            tps = _extract_tps(resp, out_toks, dt)
            if text_out:
                preview = text_out.replace("\n", " ")[:48]
                print(
                    f"  [PASS] Prompt smoke     : {endpoint.split(root_url)[-1]} · {dt * 1000:.0f} ms · "
                    f"{tps:.1f} tok/s · reply={preview!r}",
                    flush=True,
                )
            else:
                print(f"  [FAIL] Prompt smoke     : empty response ({dt * 1000:.0f} ms)", flush=True)
                all_ok = False
    except Exception as e:
        print(f"  [FAIL] Prompt smoke     : {e}", flush=True)
        all_ok = False

    # 2. Tool-call smoke check
    try:
        code, resp, dt = _post_json(endpoint, tool_payload, headers=extra_hdrs)
        if code != 200:
            print(f"  [FAIL] Tool-call smoke  : HTTP {code} ({dt * 1000:.0f} ms) — {resp}", flush=True)
            all_ok = False
        else:
            tool_name = ""
            tool_args = ""
            if tool == "claude":
                out_toks = int((resp.get("usage") or {}).get("output_tokens") or 0)
                for b in (resp.get("content") or []):
                    if isinstance(b, dict) and b.get("type") == "tool_use":
                        tool_name = str(b.get("name") or "")
                        tool_args = json.dumps(b.get("input", {}), ensure_ascii=False)
                        break
            elif tool == "codex":
                out_toks = int((resp.get("usage") or {}).get("output_tokens") or 0)
                for item in (resp.get("output") or []):
                    if isinstance(item, dict) and item.get("type") == "function_call":
                        tool_name = str(item.get("name") or "")
                        tool_args = str(item.get("arguments") or "{}")
                        break
            else:
                out_toks = int((resp.get("usage") or {}).get("completion_tokens") or 0)
                tcs = ((resp.get("choices") or [{}])[0].get("message") or {}).get("tool_calls") or []
                if tcs and isinstance(tcs[0], dict):
                    fn = tcs[0].get("function") or {}
                    tool_name = str(fn.get("name") or "")
                    tool_args = str(fn.get("arguments") or "{}")
            tps = _extract_tps(resp, out_toks, dt)
            if tool_name == "get_weather":
                print(
                    f"  [PASS] Tool-call smoke  : {tool_name}({tool_args}) · {dt * 1000:.0f} ms · {tps:.1f} tok/s",
                    flush=True,
                )
            else:
                print(
                    f"  [FAIL] Tool-call smoke  : expected get_weather, got {tool_name or 'no tool call'} ({dt * 1000:.0f} ms)",
                    flush=True,
                )
                all_ok = False
    except Exception as e:
        print(f"  [FAIL] Tool-call smoke  : {e}", flush=True)
        all_ok = False

    print(f"  Result: {'ALL CHECKS PASSED ✓' if all_ok else 'FAILED ✗'}", flush=True)
    return all_ok


def cmd_connect(repo_root: Path, argv: List[str]) -> None:
    """Handle `qwen4 connect <tool> [--write] [--check] [--dir <path>] [--port <port>]`."""
    ap = argparse.ArgumentParser(
        prog="qwen4 connect",
        description="Preview, write, or smoke-check harness configs for local qwen4_fast.",
    )
    ap.add_argument("tool", nargs="?", default="", help=f"Target client ({', '.join(CONNECT_TOOLS)})")
    ap.add_argument("--write", action="store_true", help="Safely write/merge config files (non-clobbering, with .bak backup)")
    ap.add_argument("--check", action="store_true", help="Verify /health and run live 1-prompt + 1-tool-call smoke tests")
    ap.add_argument("--dir", dest="target_dir", default=".", help="Project directory for project-local configs (default: .)")
    ap.add_argument("--port", type=int, default=0, help="Override local server port (default: auto from daemon or 8080)")
    args = ap.parse_args(argv)

    tool = args.tool.strip().lower()
    if not tool or tool not in CONNECT_TOOLS:
        if tool:
            print(f"ERROR: Unsupported client '{tool}'.", file=sys.stderr)
        print("Usage: qwen4 connect <tool> [--write] [--check] [--dir <path>]\n")
        print("Supported clients:")
        proto_map = {
            "opencode": "/v1/chat/completions",
            "claude": "/v1/messages",
            "codex": "/v1/responses",
            "pi": "/v1/chat/completions",
            "hermes": "/v1/chat/completions",
            "openclaude": "/v1/chat/completions + /v1/messages",
            "cline": "/v1/chat/completions",
        }
        for t in CONNECT_TOOLS:
            spec = _install_spec(t)
            bname = spec[0] if spec else None
            inst = "installed ✓" if (bname and _find_bin(bname)) else ("VS Code ext" if t == "cline" else "not installed")
            print(f"  {t:<12s}  {proto_map[t]:<36s}  [{inst}]")
        print("\nExamples:")
        print("  qwen4 connect claude                  # Preview .claude/settings.local.json")
        print("  qwen4 connect opencode --write        # Merge opencode.json in current directory")
        print("  qwen4 connect codex --write --check   # Configure Codex profile + run live check")
        if tool:
            sys.exit(2)
        return

    info = _load_json(SERVER_FILE)
    port = int(args.port or info.get("port") or 8080)
    st, health = probe_qwen4_health("127.0.0.1", port, timeout=1.0)
    ctx_window = int((health.get("max_seq") if st == "qwen4_fast" else info.get("max_seq")) or 65536)
    base_url = f"http://127.0.0.1:{port}/v1"
    target_dir = Path(os.path.expanduser(args.target_dir)).resolve()

    paths, preview, launch_cmd, proto = _connect_preview_spec(tool, target_dir, base_url, ctx_window)
    spec = _install_spec(tool)

    if args.write:
        written = write_harness_config(target_dir, tool, base_url, ctx_window)
        print(f"=== Connected {tool} -> {base_url} ===", flush=True)
        print(f"  Protocol : {proto}", flush=True)
        for wp in written:
            print(f"  Wrote    : {wp}", flush=True)
        print(f"  Run      : {launch_cmd}", flush=True)
        if spec and not _find_bin(spec[0]):
            print(f"  Install  : {spec[2]}", flush=True)
    elif not args.check:
        print(f"=== qwen4 connect {tool} (preview — no files modified) ===", flush=True)
        print(f"  Endpoint : {base_url} ({proto})", flush=True)
        print(f"  Context  : {ctx_window:,} tokens", flush=True)
        print(f"  Files    : {', '.join(paths)}", flush=True)
        print("\n--- Config Preview ---")
        print(preview)
        print("----------------------")
        print(f"  Run      : {launch_cmd}", flush=True)
        if spec:
            found = _find_bin(spec[0])
            if found:
                print(f"  Binary   : {found} ✓", flush=True)
            else:
                print(f"  Install  : {spec[2]}", flush=True)
        print(f"\n  Apply with : qwen4 connect {tool} --write --dir \"{target_dir}\"", flush=True)
        print(f"  Verify live: qwen4 connect {tool} --check", flush=True)

    if args.check:
        ok = _run_connect_check(tool, port)
        if not ok:
            sys.exit(1)


def _detect_doctor_gpu() -> Dict[str, Any]:
    """Detect GPU/VRAM/SM on CUDA or Apple Silicon chip/RAM on macOS."""
    if sys.platform == "darwin":
        try:
            chip = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True, stderr=subprocess.DEVNULL, timeout=2,
            ).strip() or "Apple Silicon"
        except Exception:
            chip = "Apple Silicon"
        try:
            mem_bytes = int(subprocess.check_output(
                ["sysctl", "-n", "hw.memsize"],
                text=True, stderr=subprocess.DEVNULL, timeout=2,
            ).strip())
            mem_gib = mem_bytes / (1024 ** 3)
        except Exception:
            mem_gib = 0.0
        return {"kind": "metal", "name": chip, "vram_total_mb": int(mem_gib * 1024), "mem_gib": mem_gib}

    try:
        lines = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,compute_cap,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True, stderr=subprocess.DEVNULL, timeout=3,
        ).strip().splitlines()
        gpus = []
        for ln in lines:
            p = [x.strip() for x in ln.split(",")]
            if len(p) >= 5:
                gpus.append({
                    "index": p[0],
                    "name": p[1],
                    "vram_used_mb": int(float(p[2])),
                    "vram_total_mb": int(float(p[3])),
                    "cc_raw": p[4],
                    "cc_major": int(p[4].split(".")[0]),
                    "driver": p[5] if len(p) > 5 else "",
                })
        if gpus:
            cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
            pick = None
            if cvd and cvd not in ("all", "-1"):
                fid = cvd.split(",")[0].strip()
                pick = next((g for g in gpus if g["index"] == fid), None)
            if pick is None:
                pick = max(gpus, key=lambda g: (g["vram_total_mb"], g["cc_major"]))
            pick["kind"] = "cuda"
            return pick
    except Exception:
        pass
    return {"kind": "none"}


def _detect_host_ram_gib() -> Tuple[float, bool]:
    """Return (ram_gib, is_wsl2)."""
    is_wsl = False
    try:
        if sys.platform.startswith("linux"):
            ver = Path("/proc/version").read_text(errors="ignore").lower()
            is_wsl = ("microsoft" in ver) or ("wsl" in ver)
            for ln in Path("/proc/meminfo").read_text().splitlines():
                if ln.startswith("MemTotal:"):
                    return int(ln.split()[1]) / (1024 * 1024), is_wsl
        elif sys.platform == "darwin":
            b = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, timeout=2).strip())
            return b / (1024 ** 3), False
        elif os.name == "nt":
            import ctypes
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]
            st = MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return st.ullTotalPhys / (1024 ** 3), False
    except Exception:
        pass
    return 0.0, is_wsl


def _disk_free_gib(path: Path) -> Optional[float]:
    cur = path
    try:
        while not cur.exists() and cur.parent != cur:
            cur = cur.parent
        if cur.exists():
            return shutil.disk_usage(str(cur)).free / (1024 ** 3)
    except Exception:
        pass
    return None


def cmd_doctor(repo_root: Path, argv: List[str]) -> None:
    """Handle `qwen4 doctor` — crisp diagnostic table of hardware, binary, weights, harnesses & live server."""
    ap = argparse.ArgumentParser(prog="qwen4 doctor", description="Run qwen4_fast environment & server diagnostics.")
    ap.add_argument("--port", type=int, default=0, help="Override local server port to inspect")
    ap.add_argument("--models-dir", default=None, help="Override models directory to check")
    args = ap.parse_args(argv)

    st_data = _load_json(STATE_FILE)
    srv_info = _load_json(SERVER_FILE)
    port = int(args.port or srv_info.get("port") or 8080)

    gpu = _detect_doctor_gpu()
    ram_gib, is_wsl = _detect_host_ram_gib()

    # Determine weights track
    saved_track = st_data.get("track", "auto")
    if gpu.get("kind") == "metal":
        w_track = "iq3_xxs"
        expected_bins = [repo_root / "qwen4_fast_metal"]
    elif saved_track == "nvfp4" or (saved_track == "auto" and gpu.get("kind") == "cuda" and gpu.get("cc_major", 0) >= 12 and gpu.get("vram_total_mb", 0) >= 28000):
        w_track = "nvfp4"
        ext = ".exe" if os.name == "nt" else ""
        expected_bins = [repo_root / f"qwen4_fast{ext}", repo_root / f"qwen4_fast_iq{ext}"]
    elif saved_track == "ud_iq4_xs" or (saved_track == "auto" and gpu.get("kind") == "cuda" and gpu.get("vram_total_mb", 0) >= 22000):
        w_track = "ud_iq4_xs"
        ext = ".exe" if os.name == "nt" else ""
        expected_bins = [repo_root / f"qwen4_fast_iq{ext}", repo_root / f"qwen4_fast{ext}"]
    else:
        w_track = "iq3_xxs"
        ext = ".exe" if os.name == "nt" else ""
        expected_bins = [repo_root / f"qwen4_fast_iq{ext}", repo_root / f"qwen4_fast{ext}"]

    # Verify cached weights via download_weights.py --resolve-only
    dl_script = repo_root / "tools" / "download_weights.py"
    resolve_info: Dict[str, Any] = {}
    if dl_script.exists():
        rcmd = [sys.executable, str(dl_script), "--track", w_track, "--resolve-only"]
        explicit_md = args.models_dir or st_data.get("models_dir")
        if explicit_md:
            rcmd.extend(["--models-dir", str(explicit_md)])
        try:
            out = subprocess.check_output(rcmd, text=True, stderr=subprocess.DEVNULL, timeout=10).strip()
            resolve_info = json.loads(out)
        except Exception:
            resolve_info = {}

    models_dir = Path(resolve_info.get("models_dir") or args.models_dir or st_data.get("models_dir") or (STATE_DIR / "models"))
    free_gib = _disk_free_gib(models_dir)

    rows: List[Tuple[str, str]] = []
    # 1. OS / Arch
    os_str = f"{platform.system()} {platform.release()} ({platform.machine()}) · Python {platform.python_version()}"
    rows.append(("OS / Arch", os_str))

    # 2. GPU / Accelerator
    if gpu.get("kind") == "metal":
        rows.append(("Accelerator", f"{gpu['name']} ({gpu['mem_gib']:.0f} GiB Unified RAM · Metal 3.1)"))
    elif gpu.get("kind") == "cuda":
        sm = gpu["cc_raw"].replace(".", "")
        drv = f" · driver {gpu['driver']}" if gpu.get("driver") else ""
        rows.append((
            "GPU / VRAM",
            f"{gpu['name']} ({gpu['vram_used_mb']:,} / {gpu['vram_total_mb']:,} MiB · sm_{sm}{drv})",
        ))
    else:
        rows.append(("GPU / VRAM", "! No NVIDIA GPU (nvidia-smi) or Apple Silicon detected"))

    # 3. Host / WSL2 RAM
    if ram_gib > 0:
        wsl_tag = " (WSL2)" if is_wsl else ""
        rows.append(("Host RAM", f"{ram_gib:.1f} GiB{wsl_tag}"))
    else:
        rows.append(("Host RAM", "unknown"))

    # 4. Models Dir & Disk Free
    disk_str = f"{free_gib:.1f} GiB free" if free_gib is not None else "disk free unknown"
    rows.append(("Models Dir", f"{models_dir} ({disk_str})"))

    # 5. Cached Weights
    if resolve_info.get("manifest_verified"):
        c_bytes = int(resolve_info.get("cached_bytes") or 0)
        sz_str = f"{c_bytes / (1024 ** 3):.2f} GiB" if c_bytes > 0 else "complete"
        rows.append(("Weights Cache", f"✓ {w_track} verified ({sz_str})"))
    elif resolve_info.get("cached"):
        rows.append(("Weights Cache", f"✓ {w_track} core files present (manifest unverified)"))
    else:
        rows.append(("Weights Cache", f"! {w_track} not downloaded yet (run `bash deploy.sh` or `qwen4`)"))

    # 6. Engine Binary + GEN_S + release tag
    rel_tag = str(st_data.get("binary_release_tag") or "untracked")
    found_bins = [b for b in expected_bins if b.is_file()]
    if found_bins:
        primary_bin = found_bins[0]
        sz_mb = primary_bin.stat().st_size / (1024 * 1024)
        gen_s = _binary_supports_sampling(primary_bin)
        samp_lbl = "GEN_S sampling ✓" if gen_s else "legacy greedy only (run `qwen4 update`)"
        rows.append(("Engine Binary", f"{primary_bin} ({sz_mb:.1f} MiB)"))
        rows.append(("Binary Caps", f"{samp_lbl} · release={rel_tag}"))
    else:
        rows.append(("Engine Binary", f"✗ missing ({expected_bins[0].name}) · release={rel_tag}"))

    # 7. CLI Shim
    shim_p = (STATE_DIR / "bin" / "qwen4.cmd") if os.name == "nt" else (Path.home() / ".local" / "bin" / "qwen4")
    if shim_p.exists():
        in_path = shutil.which("qwen4") is not None
        rows.append(("CLI Shim", f"✓ {shim_p}" + ("" if in_path else " (add parent dir to PATH)")))
    else:
        rows.append(("CLI Shim", f"! not installed (run: python3 tools/scaffold.py --install-shim)"))

    # 8. Installed Harnesses
    installed_h: List[str] = []
    missing_h: List[str] = []
    for h in ("opencode", "claude", "codex", "pi", "hermes", "openclaude"):
        if _find_bin(h):
            installed_h.append(h)
        else:
            missing_h.append(h)
    h_str = (
        f"✓ {', '.join(installed_h)}" if installed_h else "none installed"
    )
    if missing_h:
        h_str += f"  (available via `qwen4 connect`: {', '.join(missing_h)})"
    rows.append(("Harnesses", h_str))

    # 9. Live Server /health + /v1/telemetry
    hst, hdata = probe_qwen4_health("127.0.0.1", port, timeout=1.5)
    if hst == "qwen4_fast":
        telem = probe_qwen4_telemetry("127.0.0.1", port, timeout=1.5)
        samp_on = telem.get("sampling_enabled", hdata.get("sampling_enabled"))
        samp_tag = "GEN_S" if samp_on else "greedy"
        rows.append((
            "Server Health",
            f"✓ RUNNING on http://127.0.0.1:{port} (PID {hdata.get('pid', '?')} · {hdata.get('backend', '?')})",
        ))
        if telem:
            v_str = _format_vram_line(telem)
            req_t = int(telem.get("requests_total", 0))
            last_dec = float(telem.get("last_decode_tps", 0.0))
            last_acc = float(telem.get("last_avg_accept", 1.0))
            t_parts = [
                f"ctx={telem.get('max_seq', '?')}",
                f"sampling={samp_tag}",
                f"reqs={req_t}",
                f"up={_fmt_uptime(float(telem.get('uptime_sec', 0.0)))}",
            ]
            if req_t > 0 or last_dec > 0:
                t_parts.append(f"last={last_dec:.1f} tok/s ({last_acc:.2f}×)")
            if v_str:
                t_parts.append(v_str)
            rows.append(("Telemetry", " · ".join(t_parts)))
    else:
        rows.append(("Server Health", f"· not running on port {port} (start anytime with: qwen4)"))

    print("=== qwen4_fast Doctor ===", flush=True)
    for k, v in rows:
        print(f"  {k:<15s}: {v}", flush=True)


def _platform_release_asset_name() -> Optional[str]:
    mach = platform.machine().lower()
    if sys.platform == "darwin" and mach in ("arm64", "aarch64"):
        return "qwen4_fast-macos-arm64.tar.gz"
    if os.name == "nt" and mach in ("amd64", "x86_64"):
        return "qwen4_fast-windows-x86_64.zip"
    if sys.platform.startswith("linux") and mach in ("x86_64", "amd64"):
        return "qwen4_fast-linux-x86_64.tar.gz"
    return None


def _github_headers() -> Dict[str, str]:
    hdrs = {
        "User-Agent": "qwen4_fast-updater",
        "Accept": "application/vnd.github+json",
    }
    tok = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if tok:
        hdrs["Authorization"] = f"Bearer {tok.strip()}"
    return hdrs


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().lower()


def _parse_sha256sums(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for ln in text.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        m = re.match(r"^([0-9a-fA-F]{64})\s+\*?(.+)$", s)
        if m:
            digest = m.group(1).lower()
            fname = m.group(2).strip().lstrip("./")
            out[fname] = digest
            out[Path(fname).name] = digest
    return out


def _safe_extract_archive(archive_path: Path, dest_dir: Path) -> List[Path]:
    """Safely extract .tar.gz or .zip into dest_dir, blocking path traversal, returning extracted files."""
    extracted: List[Path] = []
    dest_resolved = dest_dir.resolve()
    if archive_path.name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                target = (dest_resolved / member.filename).resolve()
                if dest_resolved not in target.parents:
                    raise RuntimeError(f"Unsafe zip member path: {member.filename}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                extracted.append(target)
    else:
        with tarfile.open(archive_path, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                target = (dest_resolved / member.name).resolve()
                if dest_resolved not in target.parents:
                    raise RuntimeError(f"Unsafe tar member path: {member.name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is not None:
                    with src, open(target, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    extracted.append(target)
    return extracted


def cmd_update(repo_root: Path, argv: List[str]) -> None:
    """Handle `qwen4 update [--check] [--force]` — check/download/verify/atomically swap release binaries."""
    ap = argparse.ArgumentParser(prog="qwen4 update", description="Check for or install latest prebuilt qwen4_fast engine binaries.")
    ap.add_argument("--check", action="store_true", help="Only check current vs latest GitHub Release version and exit")
    ap.add_argument("--force", action="store_true", help="Re-download and install even if recorded release tag matches")
    args = ap.parse_args(argv)

    asset_name = _platform_release_asset_name()
    api_url = os.environ.get("QWEN4_RELEASE_API_URL") or f"https://api.github.com/repos/{RELEASE_REPO}/releases/latest"

    try:
        req = urllib.request.Request(api_url, headers=_github_headers())
        with urllib.request.urlopen(req, timeout=15) as resp:
            rel = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"ERROR: Could not query GitHub Releases ({api_url}): {e}", file=sys.stderr)
        sys.exit(1)

    latest_tag = str(rel.get("tag_name") or "").strip()
    published_at = str(rel.get("published_at") or "")[:10]
    html_url = str(rel.get("html_url") or f"https://github.com/{RELEASE_REPO}/releases")
    assets = rel.get("assets") or []

    st = _load_json(STATE_FILE)
    current_tag = str(st.get("binary_release_tag") or "").strip()
    up_to_date = bool(current_tag and latest_tag and current_tag == latest_tag)

    target_asset = next((a for a in assets if isinstance(a, dict) and a.get("name") == asset_name), None)
    sums_asset = next(
        (a for a in assets if isinstance(a, dict) and str(a.get("name", "")).lower() == "sha256sums.txt"),
        None,
    )

    print("=== qwen4_fast Update ===", flush=True)
    print(f"  Current version : {current_tag or 'untracked (local build or pre-v0.3.0)'}", flush=True)
    print(f"  Latest release  : {latest_tag or 'unknown'}" + (f" ({published_at})" if published_at else ""), flush=True)
    print(f"  Release URL     : {html_url}", flush=True)
    if asset_name:
        if target_asset:
            sz_mb = float(target_asset.get("size") or 0) / (1024 * 1024)
            print(f"  Platform asset  : {asset_name} ({sz_mb:.1f} MiB)", flush=True)
        else:
            print(f"  Platform asset  : {asset_name} (not attached to {latest_tag})", flush=True)
    else:
        print(f"  Platform asset  : unsupported prebuilt arch ({platform.system()} {platform.machine()})", flush=True)

    if args.check:
        if up_to_date:
            print(f"  Status          : ✓ Up to date ({latest_tag}).", flush=True)
        else:
            print(f"  Status          : ↑ Update available ({current_tag or 'untracked'} -> {latest_tag}). Run: qwen4 update", flush=True)
        return

    if up_to_date and not args.force:
        print(f"  ✓ Already up to date ({latest_tag}). Pass --force to reinstall.", flush=True)
        return

    if not asset_name:
        print("ERROR: No prebuilt binary archive for this OS/architecture. Build from source: bash deploy.sh --build-from-source", file=sys.stderr)
        sys.exit(1)
    if not target_asset or not target_asset.get("browser_download_url"):
        avail = ", ".join(str(a.get("name")) for a in assets if isinstance(a, dict)) or "none"
        print(f"ERROR: Asset {asset_name} not found in release {latest_tag} (available: {avail}).", file=sys.stderr)
        sys.exit(1)

    dl_url = str(target_asset["browser_download_url"])
    # Stage inside repo_root so final os.replace() stays atomic on the same filesystem
    with tempfile.TemporaryDirectory(prefix=".qwen4_update_", dir=str(repo_root)) as tmp_str:
        tmp_dir = Path(tmp_str)
        archive_path = tmp_dir / asset_name
        print(f"  Downloading {asset_name}...", flush=True)
        try:
            dreq = urllib.request.Request(dl_url, headers={"User-Agent": "qwen4_fast-updater"})
            with urllib.request.urlopen(dreq, timeout=180) as resp, open(archive_path, "wb") as out_f:
                shutil.copyfileobj(resp, out_f, length=1024 * 1024)
        except Exception as e:
            print(f"ERROR: Failed to download {dl_url}: {e}", file=sys.stderr)
            sys.exit(1)

        actual_sha = _sha256_file(archive_path)
        if sums_asset and sums_asset.get("browser_download_url"):
            try:
                sreq = urllib.request.Request(str(sums_asset["browser_download_url"]), headers={"User-Agent": "qwen4_fast-updater"})
                with urllib.request.urlopen(sreq, timeout=30) as sresp:
                    sums_txt = sresp.read().decode("utf-8", errors="replace")
                sums_map = _parse_sha256sums(sums_txt)
                expected_sha = sums_map.get(asset_name)
                if expected_sha:
                    if actual_sha != expected_sha:
                        print(
                            f"ERROR: SHA-256 mismatch for {asset_name}!\n"
                            f"  Expected: {expected_sha}\n"
                            f"  Got     : {actual_sha}\n"
                            f"  Aborting update without modifying existing binaries.",
                            file=sys.stderr,
                        )
                        sys.exit(1)
                    print(f"  ✓ SHA-256 verified ({actual_sha[:16]}...)", flush=True)
                else:
                    print(f"  Note: {asset_name} not listed in SHA256SUMS.txt (sha256={actual_sha[:16]}...).", flush=True)
            except Exception as e:
                print(f"ERROR: Failed to fetch/verify SHA256SUMS.txt: {e}", file=sys.stderr)
                sys.exit(1)
        else:
            print(f"  Note: SHA256SUMS.txt not attached to {latest_tag} (archive sha256={actual_sha[:16]}...).", flush=True)

        extract_dir = tmp_dir / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)
        try:
            extracted_files = _safe_extract_archive(archive_path, extract_dir)
        except Exception as e:
            print(f"ERROR: Failed to extract {asset_name}: {e}", file=sys.stderr)
            sys.exit(1)

        known_bins = {"qwen4_fast", "qwen4_fast_iq", "qwen4_fast_metal", "qwen4_fast.exe", "qwen4_fast_iq.exe"}
        if not any(f.name in known_bins for f in extracted_files):
            print("ERROR: Archive did not contain any expected qwen4_fast engine binary.", file=sys.stderr)
            sys.exit(1)

        # Cleanly stop active daemon before swapping binaries
        srv_info = _load_json(SERVER_FILE)
        srv_port = int(srv_info.get("port") or 8080)
        was_running = probe_qwen4_health("127.0.0.1", srv_port, timeout=1.0)[0] == "qwen4_fast"
        if was_running:
            print("  Active qwen4_fast daemon detected — stopping cleanly before binary swap...", flush=True)
            stop_daemon()

        installed: List[Path] = []
        backed_up: List[Tuple[Path, Path]] = []
        for src_file in extracted_files:
            dest = repo_root / src_file.name
            if dest.exists():
                prev_bak = dest.with_name(dest.name + ".prev")
                shutil.copy2(dest, prev_bak)
                backed_up.append((prev_bak, dest))
            staged = repo_root / f".{src_file.name}.new.{os.getpid()}"
            shutil.copy2(src_file, staged)
            if os.name != "nt" and src_file.name in known_bins:
                staged.chmod(0o755)
            os.replace(staged, dest)
            installed.append(dest)

    st["binary_release_tag"] = latest_tag
    st["binary_updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    _save_json(STATE_FILE, st)

    print(f"  ✓ Updated to {latest_tag}:", flush=True)
    for p in installed:
        cap = ""
        if p.name in {"qwen4_fast", "qwen4_fast_iq", "qwen4_fast_metal", "qwen4_fast.exe", "qwen4_fast_iq.exe"}:
            cap = " (GEN_S sampling ✓)" if _binary_supports_sampling(p) else " (greedy)"
        print(f"    - {p}{cap}", flush=True)
    if backed_up:
        print("  Rollback instructions (previous binary saved to .prev):", flush=True)
        for prev_bak, dest in backed_up:
            if os.name == "nt":
                print(f'    Move-Item -Force "{prev_bak}" "{dest}"', flush=True)
            else:
                print(f'    mv -f "{prev_bak}" "{dest}"', flush=True)
    if was_running:
        print("  Daemon was stopped for the update. Restart anytime with: qwen4", flush=True)


def install_qwen4_cli_shim(repo_root: Path, py_bin: str) -> Optional[Path]:
    """Install a lightweight Day-2 `qwen4` command into ~/.local/bin (or ~/.qwen4_fast/bin on Windows)."""
    if os.name == "nt":
        bin_dir = STATE_DIR / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        shim = bin_dir / "qwen4.cmd"
        shim.write_text(
            "@echo off\r\n"
            "rem qwen4 Day-2 CLI: connect | doctor | update | status | stop | opencode | chat | --phone\r\n"
            f'"{py_bin}" "{repo_root / "tools" / "scaffold.py"}" %*\r\n',
            encoding="utf-8",
        )
        return shim
    bin_dir = Path.home() / ".local" / "bin"
    try:
        bin_dir.mkdir(parents=True, exist_ok=True)
        shim = bin_dir / "qwen4"
        shim.write_text(
            "#!/usr/bin/env bash\n"
            "# qwen4 Day-2 CLI: connect | doctor | update | status | stop | opencode | chat | --phone\n"
            f'exec "{py_bin}" "{repo_root / "tools" / "scaffold.py"}" "$@"\n',
            encoding="utf-8",
        )
        shim.chmod(0o755)
        return shim
    except OSError:
        return None


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent

    # Support friendly Day-2 subcommands:
    # `qwen4 connect ...`, `qwen4 doctor`, `qwen4 update`, `qwen4 status`,
    # `qwen4 stop`, `qwen4 opencode`, `qwen4 chat`, `qwen4 --phone`, etc.
    argv = list(sys.argv[1:])
    if argv and not argv[0].startswith("-"):
        sub = argv[0].lower()
        rest = argv[1:]
        if sub == "stop":
            stop_daemon()
            return
        if sub == "status":
            sp = argparse.ArgumentParser(prog="qwen4 status", description="Show warm server daemon status & live telemetry.")
            sp.add_argument("--port", type=int, default=0, help="Override local server port")
            sargs = sp.parse_args(rest)
            show_daemon_status(port_override=sargs.port or None)
            return
        if sub == "doctor":
            cmd_doctor(repo_root, rest)
            return
        if sub == "update":
            cmd_update(repo_root, rest)
            return
        if sub == "connect":
            cmd_connect(repo_root, rest)
            return
        if sub == "help":
            argv = ["--help"]
        elif sub in ("chat", "ui", "browser"):
            argv = ["--harness", "browser"] + rest
        elif sub in ALL_HARNESSES:
            argv = ["--harness", sub] + rest

    ap = argparse.ArgumentParser(
        prog="qwen4",
        description="qwen4_fast Day-2 CLI, interactive harness launcher & project scaffolder",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Day-2 subcommands:\n"
            "  qwen4                         Launch interactive picker (OpenCode / Browser Chat / API)\n"
            "  qwen4 opencode                Start/reuse daemon and launch OpenCode\n"
            "  qwen4 chat                    Start/reuse daemon and open Browser Chat UI\n"
            "  qwen4 --phone                 Expose over Tailscale/LAN with Bearer token + QR code\n"
            "  qwen4 connect <tool> [opts]   Preview/write/smoke-check client configs\n"
            "                                (opencode, claude, codex, pi, hermes, openclaude, cline)\n"
            "  qwen4 doctor                  Inspect hardware, binary GEN_S caps, weights & server\n"
            "  qwen4 update [--check]        Check for or install latest prebuilt release binary\n"
            "  qwen4 status                  Show live server status, VRAM & decode tok/s telemetry\n"
            "  qwen4 stop                    Stop warm server daemon and free GPU memory\n"
        ),
    )
    ap.add_argument("--models-dir", default=None, help="Path to models directory (auto-detects ~/.qwen4_fast/models or ./models)")
    ap.add_argument("--track", choices=["auto", "nvfp4", "ud_iq4_xs", "iq3_xxs", "metal"], default="auto")
    ap.add_argument("--fp6", action="store_true")
    ap.add_argument("--fp4", action="store_true")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--harness", choices=sorted(ALL_HARNESSES), default="auto")
    ap.add_argument("--project", default="", help="Project folder name or path")
    ap.add_argument("--phone", "--lan", dest="phone", action="store_true", help="Expose on Tailscale/LAN with Bearer token + QR code")
    ap.add_argument("--collect-choices", default="", help="Collect interactive choices up front and write JSON to this path")
    ap.add_argument("--apply-choices", default="", help="Load choices from JSON written by --collect-choices")
    ap.add_argument("--install-shim", action="store_true", help="Install Day-2 `qwen4` CLI shim and exit")
    ap.add_argument("--status", action="store_true", help="Show warm server daemon status")
    ap.add_argument("--stop", action="store_true", help="Stop warm server daemon and free GPU memory")
    ap.add_argument("--dry-run", action="store_true", help="Scaffold files without booting the GPU server")
    args = ap.parse_args(argv)

    if args.stop:
        stop_daemon()
        return
    if args.status:
        show_daemon_status(port_override=args.port if any(a == "--port" or a.startswith("--port=") for a in argv) else None)
        return
    if args.install_shim:
        p = install_qwen4_cli_shim(repo_root, sys.executable)
        if p:
            print(f"  ✓ Installed Day-2 command: {p}", flush=True)
        return

    if args.collect_choices:
        choices = collect_choices_interactive(
            default_harness=args.harness,
            default_project=args.project,
            default_phone=args.phone,
            allow_install_now=not args.dry_run,
        )
        _save_json(Path(args.collect_choices), choices)
        return

    prev = _load_json(STATE_FILE)
    if args.apply_choices and Path(args.apply_choices).exists():
        choices = _load_json(Path(args.apply_choices))
        harness = choices.get("harness", args.harness)
        project_raw = choices.get("project", args.project)
        phone = bool(choices.get("phone", args.phone))
    else:
        choices = collect_choices_interactive(
            default_harness=args.harness,
            default_project=args.project,
            default_phone=args.phone,
            allow_install_now=not args.dry_run,
        )
        harness = choices["harness"]
        project_raw = choices["project"]
        phone = bool(choices["phone"])

    # Resolve models_dir cleanly without ever duplicating weights
    models_dir = args.models_dir or prev.get("models_dir")
    if not models_dir:
        try:
            sys.path.insert(0, str(repo_root / "tools"))
            import download_weights as dw
            t = args.track if args.track in ("nvfp4", "ud_iq4_xs", "iq3_xxs") else "iq3_xxs"
            p, _ = dw.resolve_models_dir(None, t, repo_root)
            models_dir = str(p)
        except Exception:
            models_dir = str(repo_root / "models")

    track = args.track if args.track != "auto" else prev.get("track", "auto")
    prec_flag = "--fp4" if args.fp4 else ("--fp6" if args.fp6 else prev.get("prec_flag", "--fp6"))
    project_dir = resolve_project_dir(project_raw, repo_root)

    # Save choices for instant Day-2 relaunch!
    st = _load_json(STATE_FILE)
    st.update({
        "harness": harness,
        "project_dir": str(project_dir),
        "models_dir": str(models_dir),
        "track": track,
        "prec_flag": prec_flag,
        "port": args.port,
        "phone": phone,
    })
    _save_json(STATE_FILE, st)
    install_qwen4_cli_shim(repo_root, sys.executable)

    if args.dry_run:
        ctx_win = 262144 if track == "nvfp4" else (16384 if track == "metal" else 65536)
        base_url = f"http://127.0.0.1:{args.port}/v1"
        created = scaffold_project_files(project_dir, harness, base_url, ctx_win)
        print(f"[dry-run] harness={harness} project={project_dir} ctx={ctx_win} created={created}")
        return

    bind_host = "0.0.0.0" if phone else args.host
    api_key = _ensure_api_token() if (phone or bind_host not in ("127.0.0.1", "localhost")) else ""

    serve_script = repo_root / "tools" / "serve.py"
    active_port, health_data, _ = start_or_reuse_daemon(
        serve_script=serve_script,
        models_dir=str(models_dir),
        track=track,
        prec_flag=prec_flag,
        host=bind_host,
        port=args.port,
        api_key=api_key,
    )
    launch_harness_session(
        harness=harness,
        project_dir=project_dir,
        port=active_port,
        health_data=health_data,
        phone=phone,
        api_key=api_key,
    )


if __name__ == "__main__":
    main()
